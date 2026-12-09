# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-TP settled-step native tail release; host nominations never authorize free."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from types import MethodType


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def committed(workers, request_ids, n):
    """Require the same actual owner, generation and Target commit on both TP ranks."""
    if len(workers) != 2 or {row.get("rank") for row in workers} != {0, 1}:
        return False
    if workers[0].get("target_id") != workers[1].get("target_id"):
        return False
    for request_id in request_ids:
        rows = [worker.get("commits", {}).get(request_id) for worker in workers]
        if rows[0] is None or rows[0] != rows[1]:
            return False
        row = rows[0]
        if row.get("prefill") or row.get("n") != n or row.get("m") != n + 1:
            return False
        consumed = row.get("consumed")
        if (
            not consumed
            or len(consumed) != 5
            or tuple(consumed[:3]) != (request_id, row.get("slot"), row.get("generation"))
            or consumed[4] != n
        ):
            return False
        if any(worker.get("failed") or row.get("target_id") != worker.get("target_id") for worker in workers):
            return False
        for worker in workers:
            if worker.get("resident", {}).get(request_id) != row.get("slot"):
                return False
            if tuple(worker.get("generations", {}).get(request_id, ())) != (row.get("slot"), row.get("generation")):
                return False
    return True


def cookie(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def both_ranks(rows):
    require(len(rows) == 2 and {row["rank"] for row in rows} == {0, 1}, "Both TP ranks must acknowledge")
    comparable = [{key: value for key, value in row.items() if key != "rank"} for row in rows]
    require(comparable[0] == comparable[1], "TP reclaim receipts differ")
    return comparable[0]


def expand_ids(native_ids, factor):
    require(type(factor) is int and factor > 0, "Positive kernel blocks per native block required")
    return [block_id * factor + offset for block_id in native_ids for offset in range(factor)]


def native_ids(kernel_ids, factor):
    require(type(factor) is int and factor > 0 and len(kernel_ids) % factor == 0, "Invalid expanded kernel row length")
    result = [kernel_ids[index] // factor for index in range(0, len(kernel_ids), factor)]
    require(expand_ids(result, factor) == kernel_ids, "Kernel IDs are not contiguous native-block expansions")
    return result


class WorkerReclaimProtocol:
    def __init__(self, worker, *, allow_live=False, allow_calibrated=False):
        self.runner, self.rank = worker.model_runner, worker.rank
        self.controller = self.runner.speculator.adaptive_budget
        require(
            self.controller is not None and (self.controller.profile is None or allow_calibrated),
            "Real continuous controller required; calibrated reuse must be explicit",
        )
        config = self.runner.vllm_config
        require(not config.parallel_config.enable_fault_tolerance, "Failed transitions cannot use automatic recovery")
        require(config.model_config.enforce_eager and not config.scheduler_config.async_scheduling, "Sync eager only")
        require(
            config.parallel_config.tensor_parallel_size == 2 and config.parallel_config.pipeline_parallel_size == 1,
            "TP2/PP1 only",
        )
        require(
            self.runner.speculator.budget == 48 and self.runner.speculator.tree_config.amtb_profile == "continuous_v2",
            "C48 continuous only",
        )
        require(
            not self.runner.req_states.req_id_to_index
            or allow_live
            and self.controller.active is None
            and self.controller.completed is None,
            "Late observer activation requires a settled publication boundary",
        )
        self.initial_hard_limit = self.controller.hard_budget_limit
        # Late activation qualifies no earlier commit. Only a subsequent real
        # prepare/postprocess pair may populate self.commits.
        self.locked_n, self.target_id, self.last_epoch = None, self.controller.target_steps if allow_live else 0, 0
        self.current, self.prepared, self.failed = None, None, False
        self.prepared_factors = None
        self.installed_epoch = None
        self.commits, self.historical_peaks, self.retained = {}, {}, {}
        self.originals = []
        self.patch(self.runner, "prepare_inputs", self.prepare_inputs)
        self.patch(self.runner, "postprocess_sampled", self.postprocess)

    def patch(self, owner, name, callback):
        original = getattr(owner, name)
        self.originals.append((owner, name, original))

        def wrapped(_owner, *args, **kwargs):
            require(not self.failed, "Failed reclaim requires engine exit")
            return callback(original, *args, **kwargs)

        setattr(owner, name, MethodType(wrapped, owner))

    def prepare_inputs(self, original, *args, **kwargs):
        batch = original(*args, **kwargs)
        self.target_id += 1
        counts = batch.num_draft_tokens_per_req
        consumed = {item[0]: item for item in self.controller.last_consumed}
        rows = []
        for index, req in enumerate(batch.req_ids[: batch.num_reqs]):
            slot = int(batch.idx_mapping_np[index])
            generation = self.controller._request_generations.get(req)
            rows.append(
                dict(
                    request_id=req,
                    slot=slot,
                    generation=None if generation is None else generation[1],
                    n=0 if counts is None else int(counts[index]),
                    prefill=bool(batch.is_prefilling_np[index]),
                    m=int(batch.query_start_loc_np[index + 1] - batch.query_start_loc_np[index]),
                    consumed=consumed.get(req),
                )
            )
        self.current = dict(target_id=self.target_id, batch=batch, rows=rows)
        return batch

    def postprocess(self, original, idx_mapping, *args, **kwargs):
        current = self.current
        require(current is not None and idx_mapping is current["batch"].idx_mapping, "Commit is not this Target batch")
        result = original(idx_mapping, *args, **kwargs)
        for row in current["rows"]:
            self.commits[row["request_id"]] = dict(target_id=current["target_id"], **row)
        return result

    def transition_state(self):
        return dict(
            active=self.prepared is not None or self.installed_epoch is not None,
            poisoned=self.failed,
            prepared_epoch=None if self.prepared is None else self.prepared["epoch"],
            installed_epoch=self.installed_epoch,
            last_epoch=self.last_epoch,
        )

    def status(self):
        return dict(
            rank=self.rank,
            target_id=self.target_id,
            commits=copy.deepcopy(self.commits),
            resident=dict(self.runner.req_states.req_id_to_index),
            generations=dict(self.controller._request_generations),
            pending=dict(self.controller._publications),
            worker_constraint_peaks=dict(self.controller._live_peaks),
            last_acknowledged_retained=dict(self.retained),
            last_acknowledged_historical_successful_peak=dict(self.historical_peaks),
            failed=self.failed,
            last_epoch=self.last_epoch,
            transition=self.transition_state(),
        )

    def validate_owner(self, plan):
        require(not self.failed and self.locked_n == plan["n"] == 15, "A frozen narrow epoch is required")
        req = plan["request_id"]
        state = self.runner.req_states
        require(state.req_id_to_index.get(req) == plan["slot"], "Request no longer owns this slot")
        require(
            self.controller._request_generations.get(req) == (plan["slot"], plan["generation"]), "Stale slot generation"
        )
        commit = self.commits.get(req)
        require(commit is not None and commit["target_id"] == plan["target_id"], "Stale/missing commit epoch")
        require(not commit["prefill"] and commit["n"] == 15 and commit["m"] == 16, "No actual N15/M16 Target commit")
        require(commit["generation"] == plan["generation"] and commit["slot"] == plan["slot"], "Commit owner differs")
        require(
            self.controller.active is None and self.controller.completed is None,
            "Proposal is still being built/published",
        )
        pending = self.controller._publications.get(req)
        require(
            pending is not None and pending[1] == plan["slot"] and pending[0] <= 15,
            "A wide/stale tree is still pending",
        )
        handler = self.runner.draft_tokens_handler
        require(handler._draft_tokens_by_req.get(req) == pending[0], "Real handler publication differs")
        return commit, pending

    def tables(self, plan):
        return self.read_tables(plan["slot"], plan["old_tables"], "prepare/install precondition")

    def factors(self):
        result = list(self.runner.block_tables.blocks_per_kv_block)
        require(
            result and all(type(factor) is int and factor > 0 for factor in result),
            "Unknown native/kernel table layout",
        )
        return result

    def read_tables(self, slot, expected_native=None, phase="snapshot"):
        block_tables = self.runner.block_tables
        factors = self.factors()
        actual_native, actual_kernel = [], []
        require(expected_native is None or len(expected_native) == len(factors), "Native/kernel group count differs")
        for group, factor in enumerate(factors):
            count = int(block_tables.num_blocks.np[group, slot])
            ids = block_tables.block_tables[group].gpu[slot, :count].detach().cpu().tolist()
            detail = dict(
                rank=self.rank,
                phase=phase,
                slot=slot,
                group=group,
                blocks_per_kv_block=factor,
                kernel_actual_count=count,
                kernel_actual_ids=ids,
            )
            if expected_native is not None:
                detail.update(
                    native_expected_count=len(expected_native[group]),
                    native_expected_ids=expected_native[group],
                    kernel_expected_count=len(expected_native[group]) * factor,
                    kernel_expected_ids=expand_ids(expected_native[group], factor),
                )
            try:
                native = native_ids(ids, factor)
            except RuntimeError as error:
                detail["mapping_error"] = str(error)
                raise RuntimeError(
                    "Worker/native table mapping differs: " + json.dumps(detail, sort_keys=True)
                ) from error
            if expected_native is not None:
                expected = expected_native[group]
                expected_kernel = expand_ids(expected, factor)
                detail = dict(
                    rank=self.rank,
                    phase=phase,
                    slot=slot,
                    group=group,
                    blocks_per_kv_block=factor,
                    native_expected_count=len(expected),
                    kernel_expected_count=len(expected_kernel),
                    kernel_actual_count=count,
                    native_expected_ids=expected,
                    kernel_expected_ids=expected_kernel,
                    native_actual_ids=native,
                    kernel_actual_ids=ids,
                )
                require(
                    count == len(expected_kernel) and native == expected and ids == expected_kernel,
                    "Worker/native table mapping differs: " + json.dumps(detail, sort_keys=True),
                )
            actual_native.append(native)
            actual_kernel.append(ids)
        return dict(tables=actual_native, kernel_tables=actual_kernel, blocks_per_kv_block=factors)

    def prepare(self, plan):
        import torch

        require(type(plan["epoch"]) is int and plan["epoch"] > self.last_epoch, "Duplicate/late reclaim epoch")
        require(self.prepared is None, "An earlier prepared epoch has not closed")
        self.validate_owner(plan)
        torch.npu.synchronize()
        cursor = int(self.runner.model_state.num_accepted_tokens_gpu[plan["slot"]].detach().cpu())
        require(1 <= cursor <= 16, "Actual accepted-state cursor still references a wide tail")
        snapshot = self.tables(plan)
        self.last_epoch = plan["epoch"]
        self.prepared = copy.deepcopy(plan)
        self.prepared_factors = snapshot["blocks_per_kv_block"]
        return dict(
            rank=self.rank,
            phase="prepared",
            cookie=cookie(plan),
            epoch=plan["epoch"],
            request_id=plan["request_id"],
            slot=plan["slot"],
            generation=plan["generation"],
            target_id=plan["target_id"],
            actual_cursor=cursor,
            old_tables=snapshot["tables"],
            old_kernel_tables=snapshot["kernel_tables"],
            blocks_per_kv_block=snapshot["blocks_per_kv_block"],
        )

    def install(self, plan):
        import torch

        require(
            self.prepared == plan and self.last_epoch == plan["epoch"] and self.installed_epoch is None,
            "No matching uninstalled prepared epoch",
        )
        self.validate_owner(plan)
        self.tables(plan)
        block_tables, slot = self.runner.block_tables, plan["slot"]
        factors = self.factors()
        require(factors == self.prepared_factors, "Kernel/native layout changed after preparation")
        replacing = plan["mode"] == "reclaim"
        tables = copy.deepcopy(plan["old_tables"])
        if replacing:
            for group in plan["gdn_groups"]:
                tables[group] = tables[group][:16]
        try:
            block_tables.append_block_ids(slot, tuple(tables), overwrite=True)
            if replacing:
                for group in plan["gdn_groups"]:
                    tail = len(plan["old_tables"][group]) - 16
                    factor = factors[group]
                    block_tables.block_tables[group].stage_write(
                        slot, 16 * factor, expand_ids([plan["null_block_id"]] * tail, factor)
                    )
            block_tables.apply_staged_writes()
            torch.npu.synchronize()
            snapshot = self.read_tables(slot, tables, "installed readback")
            tails = []
            for group in plan["gdn_groups"]:
                factor = factors[group]
                start, end = 16 * factor, len(plan["old_tables"][group]) * factor
                values = block_tables.block_tables[group].gpu[slot, start:end].detach().cpu().tolist()
                native_tail = native_ids(values, factor)
                wanted = (
                    [plan["null_block_id"]] * (len(plan["old_tables"][group]) - 16)
                    if replacing
                    else plan["old_tables"][group][16:]
                )
                require(
                    native_tail == wanted and values == expand_ids(wanted, factor),
                    "Retired worker tail readback differs: "
                    + json.dumps(
                        dict(
                            rank=self.rank,
                            slot=slot,
                            group=group,
                            blocks_per_kv_block=factor,
                            native_start=16,
                            kernel_start=start,
                            native_expected_ids=wanted,
                            native_actual_ids=native_tail,
                            kernel_expected_ids=expand_ids(wanted, factor),
                            kernel_actual_ids=values,
                        ),
                        sort_keys=True,
                    ),
                )
                tails.append(
                    dict(
                        group=group,
                        native_start=16,
                        kernel_start=start,
                        blocks_per_kv_block=factor,
                        native_values=native_tail,
                        kernel_values=values,
                    )
                )
        except BaseException:
            self.failed = True
            self.controller.abort()
            raise
        self.installed_epoch = plan["epoch"]
        return dict(
            rank=self.rank,
            phase="installed",
            cookie=cookie(plan),
            epoch=plan["epoch"],
            request_id=plan["request_id"],
            slot=slot,
            generation=plan["generation"],
            **snapshot,
            tail_readback=tails,
        )

    def finalize(self, plan, historical_peak):
        require(
            not self.failed and self.prepared == plan and self.installed_epoch == plan["epoch"],
            "Cannot close an uninstalled/another/failed epoch",
        )
        req = plan["request_id"]
        if plan["mode"] == "reclaim":
            self.controller._live_peaks[req] = 15
            self.retained[req] = 15
        else:
            self.retained[req] = len(plan["old_tables"][plan["gdn_groups"][0]]) - 1
        self.historical_peaks[req] = historical_peak
        self.prepared = None
        self.prepared_factors = None
        self.installed_epoch = None
        return dict(
            rank=self.rank,
            phase="closed",
            epoch=plan["epoch"],
            request_id=req,
            current_retained=self.retained[req],
            historical_successful_peak=historical_peak,
            frozen_n=self.locked_n,
        )


class HostReclaimProtocol:
    """Only called between EngineCore steps on its owning scheduler thread."""

    def __init__(self, engine, *, allow_live=False):
        self.engine, self.scheduler = engine, engine.scheduler
        self.helper = self.scheduler._amtb_reservation
        require(self.helper is not None and self.helper._continuous, "Real continuous native reservation is required")
        require(engine.batch_queue is None, "Overlapping engine batches are unsupported")
        require(
            allow_live or not self.scheduler.running and not self.scheduler.waiting,
            "Install before requests or explicitly at the settled boundary",
        )
        require(
            not engine.vllm_config.parallel_config.enable_fault_tolerance, "Automatic state recovery is unsupported"
        )
        self.helper._ledger(idle=not allow_live)
        self.epoch, self.failed = 0, False
        self.historical_peaks = self.helper._historical_successful_peaks
        # The allocator reads _peak for retained commitment. Preserve actual
        # successful history separately when the settled protocol lowers it.
        self.transitions = []

    def stock(self):
        self.helper._ledger()
        for req, retained in self.helper._peak.items():
            self.historical_peaks[req] = max(retained, self.historical_peaks.get(req, 0))
        return dict(
            self.helper._last_stock,
            current_retained=dict(self.helper._peak),
            historical_successful_peak=dict(self.historical_peaks),
            commitment=self.helper.receipt()["committed_bound"],
        )

    def transition(self, request_id, *, mode):
        started = time.perf_counter()
        require(not self.failed and mode in ("noop-fence", "reclaim"), "Unhealthy/unknown transition")
        before = self.stock()
        require(
            request_id in self.helper._peak and any(r.request_id == request_id for r in self.scheduler.running),
            "Owner is not live",
        )
        require(self.helper._published.get(request_id, 0) <= 15, "Host still has a wide pending commitment")
        old_tables = [list(b.block_id for b in manager.req_to_blocks[request_id]) for manager in self.helper._managers]
        groups = [manager.kv_cache_group_id for manager in self.helper._gdn]
        require(
            len(groups) == 10 and all(len(old_tables[group]) > 16 for group in groups),
            "Ten real wide GDN tails required",
        )
        statuses = self.rpc("status")
        require(len(statuses) == 2 and {row["rank"] for row in statuses} == {0, 1}, "Both TP statuses required")
        commits = [row["commits"].get(request_id) for row in statuses]
        require(commits[0] is not None and commits[0] == commits[1], "Both ranks must have committed the same Target")
        commit = commits[0]
        self.epoch += 1
        plan = dict(
            epoch=self.epoch,
            mode=mode,
            request_id=request_id,
            slot=commit["slot"],
            generation=commit["generation"],
            target_id=commit["target_id"],
            n=15,
            old_tables=old_tables,
            gdn_groups=groups,
            null_block_id=self.helper._pool.null_block.block_id,
        )
        mutated = False
        try:
            prepared_rank_receipts = self.rpc("prepare", plan=plan)
            prepared = both_ranks(prepared_rank_receipts)
            require(
                prepared["phase"] == "prepared"
                and prepared["epoch"] == plan["epoch"]
                and prepared["cookie"] == cookie(plan)
                and prepared["old_tables"] == old_tables,
                "Prepared receipt is not this plan",
            )
            # After this call a partial worker table installation cannot roll back.
            mutated = True
            installed_rank_receipts = self.rpc("install", plan=plan)
            installed = both_ranks(installed_rank_receipts)
            expected = copy.deepcopy(old_tables)
            if mode == "reclaim":
                for group in groups:
                    expected[group] = expected[group][:16]
            require(
                installed["phase"] == "installed"
                and installed["epoch"] == plan["epoch"]
                and installed["cookie"] == cookie(plan)
                and installed["tables"] == expected
                and installed["blocks_per_kv_block"] == prepared["blocks_per_kv_block"]
                and installed["kernel_tables"]
                == [expand_ids(table, factor) for table, factor in zip(expected, prepared["blocks_per_kv_block"])],
                "Installed receipt is not this plan",
            )
            freed = self.trim_native(plan) if mode == "reclaim" else []
            after = self.stock()
            require(
                after["F"] - before["F"] == len(freed) and before["P"] - after["P"] == len(freed),
                "Native stock did not change by the actual freed tails",
            )
            closed_rank_receipts = self.rpc("finalize", plan=plan, historical_peak=self.historical_peaks[request_id])
            closed = both_ranks(closed_rank_receipts)
            require(
                closed["phase"] == "closed"
                and closed["epoch"] == plan["epoch"]
                and closed["current_retained"] == (15 if mode == "reclaim" else before["current_retained"][request_id])
                and closed["historical_successful_peak"] == self.historical_peaks[request_id],
                "Closure receipt differs",
            )
            receipt = dict(
                plan=plan,
                prepared=prepared,
                installed=installed,
                closed=closed,
                prepared_rank_receipts=prepared_rank_receipts,
                installed_rank_receipts=installed_rank_receipts,
                closed_rank_receipts=closed_rank_receipts,
                before=before,
                after=after,
                freed_block_ids=freed,
                transition_wall_s=time.perf_counter() - started,
                native_state_rollback_claimed=False,
            )
            self.transitions.append(receipt)
            return receipt
        except BaseException as error:
            if mutated:
                self.failed = True
                self.helper.mark_failed("Live reclaim partial mutation: " + str(error))
                self.scheduler._tree_schedule_failed = "Live reclaim failure; exit engine"
            raise

    def trim_native(self, plan):
        """Prevalidate all owners, then mutate native lists and native pool once."""
        helper, req = self.helper, plan["request_id"]
        helper._ledger()
        require(req in helper._peak and helper._published.get(req, 0) <= 15, "Host owner/pending changed")
        tails = []
        for manager in helper._gdn:
            blocks = manager.req_to_blocks[req]
            expected = plan["old_tables"][manager.kv_cache_group_id]
            require(
                [b.block_id for b in blocks] == expected and len(blocks) > 16, "Native table changed after worker ack"
            )
            require(all(b.ref_cnt == 1 and not b.is_null for b in blocks), "Shared/null tail cannot be reclaimed")
            tails.extend(blocks[16:])
        require(len({b.block_id for b in tails}) == len(tails), "Native tail blocks alias")
        for manager in helper._gdn:
            del manager.req_to_blocks[req][16:]
        helper._pool.free_blocks(reversed(tails))
        helper._peak[req] = 15
        return [b.block_id for b in tails]

    def rpc(self, action, **kwargs):
        raise NotImplementedError("A registered worker method is required")
