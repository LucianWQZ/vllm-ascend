"""CPU transition-contract tests. Fixtures do not qualify the NPU primitives."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree/reclaim_protocol.py"
spec = importlib.util.spec_from_file_location("reclaim_contract", SOURCE)
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


def test_fresh_commit_requires_both_actual_owner_generations():
    commit = dict(target_id=9, slot=2, generation=4, n=15, m=16, prefill=False, consumed=("A", 2, 4, 8, 15))
    rows = [
        dict(
            rank=rank,
            target_id=9,
            failed=False,
            resident={"A": 2},
            generations={"A": [2, 4]},
            commits={"A": copy.deepcopy(commit)},
        )
        for rank in (0, 1)
    ]
    assert dev.committed(rows, ("A",), 15)
    rows[1]["generations"]["A"][1] += 1
    assert not dev.committed(rows, ("A",), 15)


class Pool:
    def __init__(self, blocks, total):
        self.blocks, self.total = blocks, total
        self.null_block = NS(block_id=0)
        self.free_calls = []

    def get_num_free_blocks(self):
        return self.total - 1 - sum(b.ref_cnt for b in self.blocks)

    def free_blocks(self, blocks):
        blocks = list(blocks)
        self.free_calls.append([b.block_id for b in blocks])
        for block in blocks:
            assert block.ref_cnt == 1
            block.ref_cnt -= 1


class Helper:
    def __init__(self, peak=32):
        self._continuous, self._peak, self._published = True, {"A": peak, "B": peak}, {"A": 15, "B": 15}
        self._managers, blocks = [], []
        for group in range(15):
            count = peak + 1 if group < 10 else 2
            tables = {}
            for req in ("A", "B"):
                row = [NS(block_id=len(blocks) + i + 1, ref_cnt=1, is_null=False) for i in range(count)]
                blocks.extend(row)
                tables[req] = row
            self._managers.append(NS(kv_cache_group_id=group, req_to_blocks=tables))
        self._gdn = self._managers[:10]
        self._pool, self.failed = Pool(blocks, 2176), None

    def _ledger(self, idle=False):
        owned = [b for m in self._managers for row in m.req_to_blocks.values() for b in row]
        assert len({b.block_id for b in owned}) == len(owned)
        assert all(b.ref_cnt == 1 for b in owned)
        self._last_stock = dict(B=2176, F=self._pool.get_num_free_blocks(), P=len(owned))
        assert 1 + self._last_stock["F"] + self._last_stock["P"] == 2176

    def receipt(self):
        return {"committed_bound": sum(10 * (n + 1) + 16 for n in self._peak.values())}

    def mark_failed(self, reason):
        self.failed = reason


def host_fixture(*, peak=32, mismatch=None, install_failure=False):
    helper = Helper(peak)
    host = dev.HostReclaimProtocol.__new__(dev.HostReclaimProtocol)
    host.helper = helper
    host.scheduler = NS(running=[NS(request_id="A"), NS(request_id="B")], _tree_schedule_failed=None)
    host.epoch, host.failed, host.historical_peaks, host.transitions = 0, False, {}, []
    commit = dict(target_id=8, slot=0, generation=3, n=15, m=16, prefill=False)
    sequence = []

    def rpc(action, **kwargs):
        sequence.append(action)
        if action == "status":
            return [dict(rank=rank, commits={"A": commit}) for rank in (0, 1)]
        plan = kwargs["plan"]
        if action == "prepare":
            factors = [2] * 10 + [7] * 5
            rows = [
                dict(
                    rank=rank,
                    phase="prepared",
                    epoch=plan["epoch"],
                    cookie=dev.cookie(plan),
                    old_tables=copy.deepcopy(plan["old_tables"]),
                    blocks_per_kv_block=factors,
                    old_kernel_tables=[
                        dev.expand_ids(table, factor) for table, factor in zip(plan["old_tables"], factors)
                    ],
                )
                for rank in (0, 1)
            ]
        elif action == "install":
            if install_failure:
                raise RuntimeError("partial worker write failure")
            tables = copy.deepcopy(plan["old_tables"])
            if plan["mode"] == "reclaim":
                for group in plan["gdn_groups"]:
                    tables[group] = tables[group][:16]
            factors = [2] * 10 + [7] * 5
            rows = [
                dict(
                    rank=rank,
                    phase="installed",
                    epoch=plan["epoch"],
                    cookie=dev.cookie(plan),
                    tables=tables,
                    blocks_per_kv_block=factors,
                    kernel_tables=[dev.expand_ids(table, factor) for table, factor in zip(tables, factors)],
                )
                for rank in (0, 1)
            ]
        elif action == "finalize":
            rows = [
                dict(
                    rank=rank,
                    phase="closed",
                    epoch=plan["epoch"],
                    current_retained=15 if plan["mode"] == "reclaim" else peak,
                    historical_successful_peak=kwargs["historical_peak"],
                )
                for rank in (0, 1)
            ]
        if mismatch == action:
            rows[1]["epoch"] += 1
        return rows

    host.rpc = rpc
    return host, sequence


@pytest.mark.parametrize("peak,pool", [(24, 625), (32, 705), (48, 1105)])
def test_free_actual_tail_objects_and_keep_history_and_non_gdn(peak, pool):
    host, sequence = host_fixture(peak=peak)
    released = 10 * (peak - 15)
    before_other = [[b.block_id for b in manager.req_to_blocks["A"]] for manager in host.helper._managers[10:]]
    receipt = host.transition("A", mode="reclaim")
    assert sequence == ["status", "prepare", "install", "finalize"]
    assert len(receipt["freed_block_ids"]) == len(set(receipt["freed_block_ids"])) == released
    assert host.helper._pool.free_calls == [receipt["freed_block_ids"][::-1]]
    assert receipt["after"]["F"] - receipt["before"]["F"] == released
    assert receipt["before"]["P"] - receipt["after"]["P"] == released
    assert receipt["after"]["current_retained"] == {"A": 15, "B": peak}
    assert receipt["after"]["historical_successful_peak"] == {"A": peak, "B": peak}
    assert all(
        {row["rank"] for row in receipt[key]} == {0, 1}
        for key in ("prepared_rank_receipts", "installed_rank_receipts", "closed_rank_receipts")
    )
    assert [len(m.req_to_blocks["A"]) for m in host.helper._gdn] == [16] * 10
    assert [[b.block_id for b in m.req_to_blocks["A"]] for m in host.helper._managers[10:]] == before_other
    # Each causal pool admits C176 only after the retained owner is trimmed.
    assert receipt["before"]["commitment"] + 176 > pool - 1
    assert receipt["after"]["commitment"] + 176 <= pool - 1


def test_noop_fences_do_not_invent_free_capacity():
    host, sequence = host_fixture()
    receipt = host.transition("A", mode="noop-fence")
    assert sequence == ["status", "prepare", "install", "finalize"]
    assert receipt["freed_block_ids"] == [] and host.helper._pool.free_calls == []
    assert receipt["before"] == receipt["after"]


@pytest.mark.parametrize("phase", ["prepare", "install", "finalize"])
def test_missing_consensus_never_claims_success(phase):
    host, _ = host_fixture(mismatch=phase)
    with pytest.raises(RuntimeError, match="receipts differ"):
        host.transition("A", mode="reclaim")
    assert not host.transitions
    if phase == "prepare":
        assert not host.helper._pool.free_calls and not host.failed
    else:
        assert host.failed and host.helper.failed and host.scheduler._tree_schedule_failed


def test_partial_worker_mutation_requires_exit_without_host_free():
    host, _ = host_fixture(install_failure=True)
    with pytest.raises(RuntimeError, match="partial worker"):
        host.transition("A", mode="reclaim")
    assert host.failed and host.helper.failed
    assert not host.helper._pool.free_calls and host.helper._peak["A"] == 32
    with pytest.raises(RuntimeError, match="Unhealthy"):
        host.transition("A", mode="reclaim")


def test_wide_pending_rejects_before_any_worker_mutation():
    host, sequence = host_fixture()
    host.helper._published["A"] = 32
    with pytest.raises(RuntimeError, match="wide pending"):
        host.transition("A", mode="reclaim")
    assert sequence == [] and not host.helper._pool.free_calls


def worker_fixture():
    obj = dev.WorkerReclaimProtocol.__new__(dev.WorkerReclaimProtocol)
    obj.rank, obj.target_id = 0, 8
    obj.failed, obj.locked_n = False, 15
    obj.controller = NS(
        _request_generations={"A": (0, 3)},
        active=None,
        completed=None,
        _publications={"A": (15, 0, 20)},
        _live_peaks={"A": 32},
    )
    obj.runner = NS(req_states=NS(req_id_to_index={"A": 0}), draft_tokens_handler=NS(_draft_tokens_by_req={"A": 15}))
    obj.commits = {"A": dict(target_id=8, slot=0, generation=3, n=15, m=16, prefill=False)}
    obj.retained, obj.historical_peaks = {}, {}
    plan = dict(epoch=1, request_id="A", slot=0, generation=3, target_id=8, n=15, mode="reclaim")
    obj.prepared, obj.installed_epoch = copy.deepcopy(plan), None
    obj.prepared_factors = [1] * 15
    return obj, plan


@pytest.mark.parametrize("change", ["generation", "target_id", "slot"])
def test_stale_owner_or_commit_is_rejected(change):
    worker, plan = worker_fixture()
    plan[change] += 1
    with pytest.raises(RuntimeError):
        worker.validate_owner(plan)


@pytest.mark.parametrize("wide", [24, 32, 48])
def test_small_proposal_without_small_target_commit_is_rejected(wide):
    worker, plan = worker_fixture()
    worker.commits["A"]["n"] = wide
    worker.commits["A"]["m"] = wide + 1
    with pytest.raises(RuntimeError, match="actual N15"):
        worker.validate_owner(plan)


@pytest.mark.parametrize("wide", [24, 32, 48])
def test_wide_republication_after_small_commit_is_rejected(wide):
    worker, plan = worker_fixture()
    worker.controller._publications["A"] = (wide, 0, 21)
    with pytest.raises(RuntimeError, match="wide/stale"):
        worker.validate_owner(plan)


def test_duplicate_or_late_prepare_epoch_rejects_before_device_fence(monkeypatch):
    worker, plan = worker_fixture()
    worker.last_epoch = 1
    fenced = []
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(synchronize=lambda: fenced.append(True))))
    with pytest.raises(RuntimeError, match="Duplicate/late"):
        worker.prepare(plan)
    assert not fenced


def test_finalize_requires_install_and_duplicate_epoch_cannot_close():
    worker, plan = worker_fixture()
    with pytest.raises(RuntimeError, match="uninstalled"):
        worker.finalize(plan, 32)
    worker.installed_epoch = 1
    receipt = worker.finalize(plan, 32)
    assert receipt["current_retained"] == 15 and receipt["historical_successful_peak"] == 32
    assert worker.controller._live_peaks["A"] == 15
    with pytest.raises(RuntimeError, match="uninstalled"):
        worker.finalize(plan, 32)


class Matrix:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        row, column = key
        value = self.rows[row][column]
        return NS(detach=lambda: NS(cpu=lambda: NS(tolist=lambda: value))) if isinstance(column, slice) else value

    def __setitem__(self, key, value):
        row, column = key
        self.rows[row][column] = value


class StagedTables:
    def __init__(self, rows, *, fail_apply=False, factors=None):
        self.blocks_per_kv_block = factors or [1] * len(rows)
        expanded = [
            [block * factor + offset for block in row for offset in range(factor)]
            for row, factor in zip(rows, self.blocks_per_kv_block)
        ]
        self.num_blocks = NS(np=Matrix([[len(row)] for row in expanded]))
        self.block_tables = []
        self.pending, self.fail_apply, self.overwrites = [], fail_apply, []
        for group, row in enumerate(expanded):

            def stage_write(slot, start, values, group=group):
                self.pending.append((group, slot, start, list(values)))

            self.block_tables.append(NS(gpu=Matrix([list(row)]), stage_write=stage_write))

    def append_block_ids(self, slot, tables, *, overwrite):
        assert overwrite
        self.overwrites.append((slot, copy.deepcopy(tables)))
        for group, native_values in enumerate(tables):
            factor = self.blocks_per_kv_block[group]
            values = [block * factor + offset for block in native_values for offset in range(factor)]
            self.num_blocks.np[group, slot] = len(values)
            self.block_tables[group].stage_write(slot, 0, values)

    def apply_staged_writes(self):
        if self.fail_apply:
            raise RuntimeError("device table writer failed after host counts changed")
        for group, slot, start, values in self.pending:
            self.block_tables[group].gpu.rows[slot][start : start + len(values)] = values
        self.pending.clear()


@pytest.mark.parametrize("peak", [24, 32, 48])
@pytest.mark.parametrize("fail_apply", [False, True])
@pytest.mark.parametrize("factors", [[1] * 15, [2] * 10 + [7] * 5])
def test_worker_installs_only_gdn_prefixes_and_mutation_failure_is_sticky(monkeypatch, peak, fail_apply, factors):
    worker, plan = worker_fixture()
    old = [list(range(group * 100, group * 100 + (peak + 1 if group < 10 else 2))) for group in range(15)]
    plan.update(old_tables=old, gdn_groups=list(range(10)), null_block_id=9999)
    worker.prepared, worker.last_epoch = copy.deepcopy(plan), plan["epoch"]
    worker.runner.block_tables = StagedTables(old, fail_apply=fail_apply, factors=factors)
    worker.prepared_factors = factors
    aborted, synced = [], []
    worker.controller.abort = lambda: aborted.append(True)
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(synchronize=lambda: synced.append(True))))
    if fail_apply:
        with pytest.raises(RuntimeError, match="device table writer"):
            worker.install(plan)
        assert worker.failed and aborted and worker.installed_epoch is None
        with pytest.raises(RuntimeError, match="failed epoch"):
            worker.finalize(plan, peak)
    else:
        receipt = worker.install(plan)
        tables = worker.runner.block_tables
        assert receipt["tables"] == [row[:16] if group < 10 else row for group, row in enumerate(old)]
        assert [tables.num_blocks.np[group, 0] for group in range(15)] == [16 * factor for factor in factors[:10]] + [
            2 * factor for factor in factors[10:]
        ]
        assert [table.gpu.rows[0][16 * factor :] for table, factor in zip(tables.block_tables[:10], factors)] == [
            dev.expand_ids([9999] * (peak - 15), factor) for factor in factors[:10]
        ]
        assert receipt["tail_readback"] == [
            dict(
                group=group,
                native_start=16,
                kernel_start=16 * factors[group],
                blocks_per_kv_block=factors[group],
                native_values=[9999] * (peak - 15),
                kernel_values=dev.expand_ids([9999] * (peak - 15), factors[group]),
            )
            for group in range(10)
        ]
        assert [table.gpu.rows[0] for table in tables.block_tables[10:]] == [
            dev.expand_ids(row, factor) for row, factor in zip(old[10:], factors[10:])
        ]
        assert synced == [True] and not aborted
        with pytest.raises(RuntimeError, match="uninstalled prepared"):
            worker.install(plan)


def test_layout_conversion_and_real_mismatch_detail():
    assert dev.expand_ids([0, 11], 2) == [0, 1, 22, 23]
    assert dev.native_ids([0, 1, 22, 23], 2) == [0, 11]
    with pytest.raises(RuntimeError, match="contiguous"):
        dev.native_ids([22, 25], 2)
    worker, plan = worker_fixture()
    rows = [list(range(group * 100, group * 100 + (33 if group < 10 else 2))) for group in range(15)]
    worker.runner.block_tables = StagedTables(rows, factors=[2] * 10 + [7] * 5)
    wrong = copy.deepcopy(rows)
    wrong[10] = wrong[10][:1]
    with pytest.raises(RuntimeError) as caught:
        worker.read_tables(0, wrong)
    detail = str(caught.value)
    assert '"group": 10' in detail and '"blocks_per_kv_block": 7' in detail
    assert '"native_expected_count": 1' in detail and '"kernel_actual_count": 14' in detail
    assert '"native_actual_ids": [1000, 1001]' in detail


def test_noop_keeps_expanded_gdn_and_attention_maps(monkeypatch):
    worker, plan = worker_fixture()
    plan.update(
        mode="noop-fence",
        old_tables=[list(range(group * 100, group * 100 + (33 if group < 10 else 2))) for group in range(15)],
        gdn_groups=list(range(10)),
        null_block_id=0,
    )
    factors = [2] * 10 + [7] * 5
    worker.prepared, worker.last_epoch, worker.prepared_factors = copy.deepcopy(plan), 1, factors
    worker.runner.block_tables = StagedTables(plan["old_tables"], factors=factors)
    before = [list(table.gpu.rows[0]) for table in worker.runner.block_tables.block_tables]
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(synchronize=lambda: None)))
    receipt = worker.install(plan)
    assert receipt["tables"] == plan["old_tables"] and receipt["kernel_tables"] == before
    assert [table.gpu.rows[0] for table in worker.runner.block_tables.block_tables] == before
    assert all(row["native_values"] == plan["old_tables"][row["group"]][16:] for row in receipt["tail_readback"])
    assert worker.finalize(plan, 32)["current_retained"] == 32
