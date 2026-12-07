# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small host counters and an explicit native idle/drain RPC for tree runs."""


class TreeRuntimeCounters:
    def __init__(self):
        self.target_forwards = 0
        self.prefill_forwards = 0
        self.logical_query_rows = 0
        self.physical_query_rows = 0
        self.target_request_rows = 0
        self.physical_request_rows = 0
        self.target_r_histogram: dict[str, int] = {}

    def observe(self, batch) -> None:
        if getattr(batch, "is_dummy", False):
            return
        self.target_forwards += 1
        self.prefill_forwards += int(batch.has_prefill)
        self.logical_query_rows += batch.num_tokens
        self.physical_query_rows += batch.num_tokens_after_padding
        self.target_request_rows += batch.num_reqs
        self.physical_request_rows += batch.num_reqs_after_padding
        key = str(batch.num_reqs)
        self.target_r_histogram[key] = self.target_r_histogram.get(key, 0) + 1

    def snapshot(self) -> dict:
        return dict(
            target_forwards=self.target_forwards,
            prefill_forwards=self.prefill_forwards,
            logical_query_rows=self.logical_query_rows,
            physical_query_rows=self.physical_query_rows,
            target_request_rows=self.target_request_rows,
            physical_request_rows=self.physical_request_rows,
            target_r_histogram=dict(self.target_r_histogram),
        )


def tree_speculation_status(worker, *, synchronize: bool = False) -> dict:
    """Called by name on each TP worker; never substitute a client-side drain."""
    runner = worker.model_runner
    spec = getattr(runner, "speculator", None)
    shape = getattr(runner, "tree_shape", None)
    if shape is None or spec is None:
        raise ValueError("Tree runtime status requires an initialized native tree worker")
    handler = runner.draft_tokens_handler
    controller = getattr(spec, "adaptive_budget", None)

    def counts():
        return dict(
            worker_resident_slots=len(runner.req_states.req_id_to_index),
            pending_count_copies=len(getattr(handler, "_pending_counts", {})),
            pending_draft_tokens=len(handler._draft_tokens_by_req),
            active_proposal=controller is not None and controller.active is not None,
            unconsumed_proposal=controller is not None and controller.completed is not None,
        )

    before = counts()
    if synchronize:
        if any(before.values()):
            raise RuntimeError("Native requests/publications must retire before device drain")
        # Lazy loading is required: this RPC runs only inside an actual worker.
        import torch

        torch.npu.synchronize(worker.device)
    after = counts()
    if synchronize and any(after.values()):
        raise RuntimeError("Native state changed across the idle device drain")
    config = spec.tree_config
    counters = getattr(runner, "tree_runtime_counters", None)
    return dict(
        rank=worker.rank,
        device=str(worker.device),
        amtb=config.amtb,
        profile=config.amtb_profile,
        calibration_identity=getattr(spec, "calibration_identity", None),
        calibration_identity_error=getattr(spec, "calibration_identity_error", None),
        physical_capacity=spec.budget,
        native_state_slots=spec.budget + 1,
        H=spec.num_speculative_steps,
        pool=spec.candidate_size,
        child_topk=64 if config.amtb_profile else min(64, max(32, 1 << (spec.budget - 1).bit_length())),
        eager=bool(runner.model_config.enforce_eager and runner.speculative_config.enforce_eager),
        target_graphs=len(runner.cudagraph_manager.graphs),
        tree_graphs=len(spec._tree_graphs),
        failed=bool(controller is not None and controller.failed),
        synchronize_calls=int(synchronize),
        native_idle_before_synchronize=not any(before.values()),
        native_idle_after_synchronize=not any(after.values()),
        counts=after,
        counters=None if counters is None else counters.snapshot(),
        proposal_r_budget_histogram={} if controller is None else dict(controller.histogram),
        prefill_proposal_r_budget_histogram={} if controller is None else dict(controller.prefill_histogram),
        decode_proposal_r_budget_histogram={} if controller is None else dict(controller.decode_histogram),
        cohort_index=None if controller is None else controller.cohort_index,
        continuous_lifecycle=(
            None
            if controller is None or not hasattr(controller, "joined_prefills")
            else dict(
                fixed_budget=controller.fixed_budget if controller.profile is None else None,
                selection_basis="explicit-decode-preference"
                if controller.profile is None
                else controller.profile.selection_basis,
                hard_budget_limit=controller.hard_budget_limit,
                joined_prefills=controller.joined_prefills,
                slot_reuses=controller.slot_reuses,
                capacity_fallbacks=controller.capacity_fallbacks,
                target_budget_histogram=dict(controller.target_budget_histogram),
                last_consumed=controller.last_consumed,
            )
        ),
        loaded_speculator_source=spec.propose.__func__.__code__.co_filename,
        loaded_builder_source=spec.tree_builder.build.__func__.__code__.co_filename,
        loaded_handler_source=type(handler).set_draft_tokens.__code__.co_filename,
    )
