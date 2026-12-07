# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit BS1 fixed-action hooks; diagnostic only, never a service policy.

The native arm retains physical C48 and calls the original builder kernel with
N15. Its publication uses the actual slot state view, through the actual core
handler. Both arms audit real build/publication/consumption independently of
the ordered Target trace. Synchronous copies make this unsuitable for timing.
"""

import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType

LOGICAL_BUDGET = 15
PHYSICAL_CAPACITY = 48
DRAFT_HORIZON = 15


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def values(tensor):
    return tensor.detach().cpu().tolist()


def published_count(value):
    return value if type(value) is int else len(value[0]) if value is not None else 0


class SameBudgetAudit:
    """One idle worker/one builder; temporary kernel replacement is call-local."""

    def __init__(self, runner, *, mode, rank, path, kernel_module, core_publish):
        require(mode in ("native", "on"), "Unknown diagnostic arm")
        self.runner, self.mode, self.rank = runner, mode, rank
        self.path = Path(path)
        self.kernel_module, self.core_publish = kernel_module, core_publish
        self.originals = []
        self.live, self.slot_generations, self.pending = {}, {}, {}
        self.phase = None
        self.proposal_id = self.target_id = self.event_seq = 0
        self.builds = self.publications = self.consumptions = self.skips = 0
        self.current_proposal = self.completed_proposal = None
        self.failed = self.restored = False
        self.stream = self.path.open("x", encoding="utf8", buffering=1)

    def emit(self, event, **payload):
        self.event_seq += 1
        self.stream.write(
            json.dumps(
                dict(event=event, event_seq=self.event_seq, phase=self.phase, diagnostic_only=True, **payload),
                sort_keys=True,
            )
            + "\n"
        )

    def patch(self, owner, name, callback):
        original = getattr(owner, name)
        self.originals.append((owner, name, original))

        def wrapped(_owner, *args, **kwargs):
            require(not self.failed and not self.restored, "Failed/restored diagnostic requires a fresh engine")
            try:
                return callback(original, *args, **kwargs)
            except Exception as error:
                self.failed = True
                self.emit("failure", operation=name, error_type=type(error).__name__, message=str(error))
                raise

        setattr(owner, name, MethodType(wrapped, owner))

    def install(self):
        runner, speculator = self.runner, self.runner.speculator
        builder, handler = speculator.tree_builder, runner.draft_tokens_handler
        controller = speculator.adaptive_budget
        require(not runner.req_states.req_id_to_index, "Install only before any real request")
        require(speculator.budget == PHYSICAL_CAPACITY, "Physical tree capacity must remain C48")
        require(handler.speculator is speculator, "Handler is not bound to this exact speculator")
        require(builder.adaptive_budget is controller, "Builder controller ownership differs")
        if self.mode == "native":
            require(controller is None, "Native fixed-action diagnostic must keep AMTB OFF")
        else:
            require(
                controller is not None and controller.fixed_budget == LOGICAL_BUDGET and controller.profile is None,
                "ON requires the real fixed15 continuous controller without calibration",
            )
            require(builder.common_top64, "ON must already declare common Top64")
        self.original_common_top64 = builder.common_top64
        # Bind the actual worker signature once. The core currently passes
        # num_speculative_tokens by keyword, but positional binding must not
        # silently turn its explicit zero-step action into an ordinary build.
        self.propose_signature = inspect.signature(speculator.propose)
        sources = {
            "builder": builder.build.__func__.__code__.co_filename,
            "speculator": speculator.propose.__func__.__code__.co_filename,
            "handler": handler.set_draft_tokens.__func__.__code__.co_filename,
            "kernel": self.kernel_module.build_tree_from_sorted_child_scores.__code__.co_filename,
            "core_publisher": self.core_publish.__code__.co_filename,
        }
        self.sources = {
            name: {"path": filename, "sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest()}
            for name, filename in sources.items()
        }
        builder.common_top64 = True
        self.patch(runner.req_states, "add_request", self.add_request)
        self.patch(runner, "_remove_request", self.remove_request)
        self.patch(runner, "prepare_inputs", self.prepare_inputs)
        self.patch(speculator, "propose", self.propose)
        self.patch(builder, "build", self.build)
        self.patch(handler, "set_draft_tokens", self.publish)
        self.emit(
            "installed",
            mode=self.mode,
            physical_C=PHYSICAL_CAPACITY,
            logical_N=LOGICAL_BUDGET,
            loaded_sources=self.sources,
        )

    def request(self, batch):
        require(batch.num_reqs == 1 and len(self.runner.req_states.req_id_to_index) == 1, "External BS1 only")
        req, slot = batch.req_ids[0], int(batch.idx_mapping_np[0])
        require(self.runner.req_states.req_id_to_index.get(req) == slot, "Actual native slot mapping changed")
        require(self.live.get(req) == (slot, self.slot_generations.get(slot)), "Stale request generation")
        return req, slot, self.slot_generations[slot]

    def add_request(self, original, req_id, *args, **kwargs):
        result = original(req_id, *args, **kwargs)
        slot = self.runner.req_states.req_id_to_index[req_id]
        require(not self.live, "Only one external request may reside in this diagnostic")
        generation = self.slot_generations.get(slot, 0) + 1
        self.slot_generations[slot] = generation
        self.live[req_id] = slot, generation
        self.pending.pop(req_id, None)
        self.emit("request_add", request_id=req_id, slot=slot, slot_generation=generation)
        return result

    def remove_request(self, original, req_id):
        previous = self.live.get(req_id)
        result = original(req_id)
        if req_id not in self.runner.req_states.req_id_to_index:
            self.live.pop(req_id, None)
            pending = self.pending.pop(req_id, None)
            self.emit("request_remove", request_id=req_id, previous_owner=previous, retired_pending=pending)
        return result

    def propose(self, original, batch, *args, **kwargs):
        owner = self.request(batch)
        require(self.current_proposal is None and self.completed_proposal is None, "Overlapping proposal")
        action = self.propose_signature.bind(batch, *args, **kwargs).arguments
        require(not action.get("dummy_run", False), "No diagnostic hooks on dummy requests")
        requested_steps = action.get("num_speculative_tokens")
        require(
            requested_steps is None or type(requested_steps) is int and requested_steps in (0, DRAFT_HORIZON),
            "Unexpected draft-step action in fixed H15 diagnostic",
        )
        self.proposal_id += 1
        self.current_proposal = dict(
            proposal_id=self.proposal_id,
            batch_id=id(batch),
            owner=owner,
            builds=0,
            requested_draft_steps=requested_steps,
        )
        try:
            result = original(batch, *args, **kwargs)
            # DFlash's zero-step path returns its physical C48 buffer without
            # constructing a tree. The core slices it to empty only later,
            # immediately before the handler. Its return width is not logical N.
            builds = self.current_proposal["builds"]
            require(builds in (0, 1), "Unexpected real builder invocation count")
            skipped = builds == 0
            require(skipped == (requested_steps == 0), "Real build/skip action differs")
            require(result.shape == (1, PHYSICAL_CAPACITY), "Proposal did not retain the real BS1 C48 buffer")
            self.completed_proposal = {**self.current_proposal, "skipped": skipped}
            self.emit("proposal_complete", **self.completed_proposal, returned_physical_shape=list(result.shape))
            return result
        finally:
            self.current_proposal = None

    def build(self, original, candidate_ids, unary_logits, draft_hidden, root_token_ids, out):
        proposal = self.current_proposal
        require(proposal is not None and proposal["builds"] == 0, "Builder outside this exact proposal")
        require(candidate_ids.shape[0] == 1 and out.tokens.shape == (1, PHYSICAL_CAPACITY), "BS1/C48 layout differs")
        builder = self.runner.speculator.tree_builder
        require(builder.common_top64, "Actual builder lost common Top64")
        controller = self.runner.speculator.adaptive_budget
        if self.mode == "on":
            require(controller.active is not None and controller.active.budget == LOGICAL_BUDGET, "ON did not freeze15")
        original_kernel = self.kernel_module.build_tree_from_sorted_child_scores
        calls = []

        def fixed_action(*args, **kwargs):
            require(self.current_proposal is proposal and args[3] is out, "Kernel belongs to another builder/layout")
            require(len(calls) == 0, "Builder invoked the kernel more than once")
            expected = PHYSICAL_CAPACITY if self.mode == "native" else LOGICAL_BUDGET
            require(kwargs.get("selection_budget") == expected, "Unexpected original builder action")
            require(builder.adaptive_budget is controller, "Controller ownership changed inside build")
            if self.mode == "native":
                require(controller is None, "Native hook cannot override any controller")
                kwargs["selection_budget"] = LOGICAL_BUDGET
            calls.append(
                dict(
                    selection_budget=kwargs["selection_budget"],
                    allow_continuous_budget=kwargs.get("allow_continuous_budget"),
                )
            )
            return original_kernel(*args, **kwargs)

        self.kernel_module.build_tree_from_sorted_child_scores = fixed_action
        try:
            result = original(candidate_ids, unary_logits, draft_hidden, root_token_ids, out)
        finally:
            # Restore the callable even on failure; this does not roll back any
            # native state. A failed diagnostic remains failed and exits engine.
            self.kernel_module.build_tree_from_sorted_child_scores = original_kernel
        require(result is out and len(calls) == 1, "Builder did not return its actual destination")
        counts = values(out.num_nodes)
        require(counts == [LOGICAL_BUDGET], "Actual kernel num_nodes is not15")
        proposal["builds"] += 1
        self.builds += 1
        self.emit("build", **proposal, actual_num_nodes=counts, physical_C=PHYSICAL_CAPACITY, kernel_call=calls[0])
        return result

    def publish(self, original, batch, draft_tokens):
        owner = self.request(batch)
        proposal = self.completed_proposal
        require(
            proposal is not None and proposal["batch_id"] == id(batch) and proposal["owner"] == owner,
            "Publication owner differs",
        )
        skipped = draft_tokens.shape[1] == 0
        require(skipped == proposal["skipped"], "Publication changed proposal skip state")
        require(owner[0] not in self.pending, "Pending tree overwritten before actual Target consumption")
        handler = self.runner.draft_tokens_handler
        if self.mode == "native" and not skipped:
            tokens = handler.req_states.draft_tokens[batch.idx_mapping, :LOGICAL_BUDGET]
            require(tokens.shape == (1, LOGICAL_BUDGET), "Actual native slot view differs")
            result = self.core_publish(handler, batch, tokens)
        else:
            result = original(batch, draft_tokens)
        count = published_count(handler._draft_tokens_by_req.get(owner[0]))
        require(
            count == (0 if skipped else LOGICAL_BUDGET), "Actual handler did not publish the requested logical width"
        )
        self.pending[owner[0]] = dict(owner=owner, proposal_id=proposal["proposal_id"], count=count)
        self.publications += 1
        self.skips += int(skipped)
        self.emit(
            "publication",
            owner=owner,
            proposal_id=proposal["proposal_id"],
            published_N=count,
            physical_C=PHYSICAL_CAPACITY,
            publication_kind="skip_empty" if skipped else "built_tree",
        )
        self.completed_proposal = None
        return result

    def prepare_inputs(self, original, *args, **kwargs):
        batch = original(*args, **kwargs)
        owner = self.request(batch)
        self.target_id += 1
        count = 0 if batch.num_draft_tokens_per_req is None else int(batch.num_draft_tokens_per_req[0])
        prefill = bool(batch.is_prefilling_np[0])
        pending = self.pending.get(owner[0])
        if prefill:
            require(pending is None and count == 0, "Fresh prefill inherited a publication")
        else:
            require(
                pending is not None and tuple(pending["owner"]) == owner, "Target consumed a stale/unknown publication"
            )
            require(count == pending["count"], "Actual Target consumption differs from the real publication")
            require(count in (0, LOGICAL_BUDGET), "Unexpected partial fixed-action consumption")
            width = int(batch.query_start_loc_np[1]) - int(batch.query_start_loc_np[0])
            require(width == count + 1 and batch.num_tokens == width, "Actual Target query shape differs from N+root")
            self.pending.pop(owner[0])
            self.consumptions += 1
        controller = self.runner.speculator.adaptive_budget
        self.emit(
            "target_consume",
            target_id=self.target_id,
            owner=owner,
            prefill=prefill,
            actual_N=count,
            actual_M=batch.num_tokens,
            physical_C=PHYSICAL_CAPACITY,
            publication=pending,
            controller_last_consumed=None if controller is None else controller.last_consumed,
            controller_live_peaks=None if controller is None else dict(controller._live_peaks),
        )
        return batch

    def set_phase(self, phase):
        require(
            phase in ("UNTRACED", "TRACED") and not self.live and not self.pending,
            "Phase change requires native retirement",
        )
        self.phase = phase
        self.emit("phase", name=phase)

    def summary(self):
        return dict(
            rank=self.rank,
            mode=self.mode,
            diagnostic_only=True,
            performance_run=False,
            failed=self.failed,
            restored=self.restored,
            live_requests=len(self.live),
            pending=len(self.pending),
            builds=self.builds,
            publications=self.publications,
            consumptions=self.consumptions,
            skipped_publications=self.skips,
            physical_C=PHYSICAL_CAPACITY,
            logical_N=LOGICAL_BUDGET,
            audit=str(self.path),
        )

    def restore(self):
        require(
            not self.runner.req_states.req_id_to_index and not self.live and not self.pending,
            "Restore requires native retirement",
        )
        require(
            self.current_proposal is None and self.completed_proposal is None, "Unpublished diagnostic proposal remains"
        )
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
        self.runner.speculator.tree_builder.common_top64 = self.original_common_top64
        self.restored = True
        self.emit("restored", native_state_rollback_claimed=False)
        self.stream.close()


def install_same_budget_audit(worker, *, mode, output_dir):
    """Explicit RPC; imported only by this diagnostic benchmark."""
    from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

    from vllm_ascend.ops.triton.spec_decode.tree import adaptive_tree

    runner = worker.model_runner
    config = runner.vllm_config
    require(
        config.model_config.enforce_eager and not config.scheduler_config.async_scheduling, "Synchronous eager only"
    )
    require(
        config.parallel_config.tensor_parallel_size == 2 and config.parallel_config.pipeline_parallel_size == 1,
        "TP2 only",
    )
    require(
        config.scheduler_config.max_num_seqs == 8 and config.model_config.max_model_len == 2048, "Frozen limits differ"
    )
    require(
        not config.cache_config.enable_prefix_caching and not config.scheduler_config.enable_chunked_prefill,
        "Frozen cache/prefill mode differs",
    )
    require(runner.kv_cache_config.num_blocks == 2176, "Frozen shared pool must be2176")
    require(runner.speculator.tree_config.amtb_profile == "continuous_v2", "Both arms require the same continuous base")
    require(runner.speculator.tree_builder.common_top64, "Both arms require the same existing common Top64")
    require(runner.tree_runtime_counters is not None, "Both arms require the same public runtime counters")
    require(not hasattr(runner, "_same_budget_audit"), "Install this diagnostic only once")
    audit = SameBudgetAudit(
        runner,
        mode=mode,
        rank=worker.rank,
        path=Path(output_dir) / f"same_budget.rank{worker.rank}.jsonl",
        kernel_module=adaptive_tree,
        core_publish=DraftTokensHandler.set_draft_tokens,
    )
    audit.install()
    runner._same_budget_audit = audit
    return {
        **audit.summary(),
        "source_file": __file__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def set_same_budget_phase(worker, *, phase):
    audit = worker.model_runner._same_budget_audit
    audit.set_phase(phase)
    return audit.summary()


def finish_same_budget_audit(worker):
    """Restore observer wrappers after complete native retirement, never state."""
    runner = worker.model_runner
    audit = runner._same_budget_audit
    require(
        not runner.req_states.req_id_to_index and not audit.failed,
        "Failed/live engine must exit without a success receipt",
    )
    trace = getattr(runner, "_target_commit_trace", None)
    if trace is not None:
        require(trace.layer0_observation is None, "M16 diagnostic must not install the old M33/M49 observer")
        for owner, name, original in reversed(trace.originals):
            setattr(owner, name, original)
        trace.emit("restored", diagnostic_only=True)
        trace.stream.close()
    audit.restore()
    return audit.summary()
