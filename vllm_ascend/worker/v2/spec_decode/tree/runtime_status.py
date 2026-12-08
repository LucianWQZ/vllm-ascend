# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small host counters and an explicit native idle/drain RPC for tree runs."""

from dataclasses import asdict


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
    reclaim = getattr(runner, "_live_reclaim", None)

    def counts():
        return dict(
            worker_resident_slots=len(runner.req_states.req_id_to_index),
            pending_count_copies=len(getattr(handler, "_pending_counts", {})),
            pending_draft_tokens=len(handler._draft_tokens_by_req),
            active_proposal=controller is not None and controller.active is not None,
            unconsumed_proposal=controller is not None and controller.completed is not None,
            reclaim_transition_active=reclaim is not None and reclaim.transition_state()["active"],
            reclaim_poisoned=reclaim is not None and reclaim.failed,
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
        backend=getattr(config, "backend", "megatree"),
        backend_capabilities=(
            None if getattr(spec.tree_builder, "capabilities", None) is None else asdict(spec.tree_builder.capabilities)
        ),
        profile=config.amtb_profile,
        live_reclaim_enabled=bool(getattr(config, "amtb_live_reclaim", False)),
        live_reclaim_control_mode=(
            "auto"
            if getattr(config, "amtb_live_reclaim", False) and controller.profile is not None
            else "fixed_calibration"
            if getattr(config, "amtb_live_reclaim", False)
            else "disabled"
        ),
        calibration_identity=getattr(spec, "calibration_identity", None),
        calibration_identity_error=getattr(spec, "calibration_identity_error", None),
        calibration_identity_prepare_s=getattr(spec, "calibration_identity_prepare_s", None),
        calibration_profile_load_s=getattr(spec, "calibration_profile_load_s", None),
        physical_capacity=spec.budget,
        native_state_slots=spec.budget + 1,
        H=spec.num_speculative_steps,
        pool=spec.candidate_size,
        child_topk=64 if config.amtb_profile else min(64, max(32, 1 << (spec.budget - 1).bit_length())),
        eager=bool(runner.model_config.enforce_eager and runner.speculative_config.enforce_eager),
        target_graphs=len(runner.cudagraph_manager.graphs),
        tree_graphs=len(spec._tree_graphs),
        failed=bool(controller is not None and controller.failed or reclaim is not None and reclaim.failed),
        reclaim_transition=None if reclaim is None else reclaim.transition_state(),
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
                upshift_holds=controller.upshift_holds,
                confirmed_upshifts=controller.confirmed_upshifts,
                target_budget_histogram=dict(controller.target_budget_histogram),
                last_consumed=controller.last_consumed,
                proposal_transition_count=controller.proposal_transition_count,
                proposal_transition_tail=list(controller.proposal_transitions),
                consumption_transition_count=controller.consumption_transition_count,
                consumption_transition_tail=list(controller.consumption_transitions),
            )
        ),
        loaded_speculator_source=spec.propose.__func__.__code__.co_filename,
        loaded_builder_source=spec.tree_builder.build.__func__.__code__.co_filename,
        loaded_builder_class=type(spec.tree_builder).__name__,
        loaded_handler_source=type(handler).set_draft_tokens.__code__.co_filename,
    )


def target_only_status(worker, *, synchronize: bool = False) -> dict:
    """Inspect a real non-speculative V2 worker and its native retirement.

    Call once while idle before warmup to enable the existing sampler's host
    counters. This does not instantiate a drafter or change its token budget.
    Tree status remains a separate RPC, including its calibration identity.
    """
    runner = worker.model_runner
    if (
        runner.speculative_config is not None
        or runner.speculator is not None
        or runner.tree_shape is not None
        or runner.num_speculative_steps != 0
        or not hasattr(runner, "tree_runtime_counters")
    ):
        raise ValueError("Target-only status requires a non-speculative V2 worker")
    handler = runner.draft_tokens_handler

    def counts():
        return dict(
            worker_resident_slots=len(runner.req_states.req_id_to_index),
            pending_count_copies=len(getattr(handler, "_pending_counts", {})),
            pending_draft_tokens=len(handler._draft_tokens_by_req),
            active_proposal=False,
            unconsumed_proposal=False,
            active_target_execution=runner.execute_model_state is not None,
        )

    before = counts()
    if runner.tree_runtime_counters is None:
        if any(before.values()):
            raise RuntimeError("Enable target-only counters while native state is idle, before warmup")
        runner.tree_runtime_counters = TreeRuntimeCounters()
    if synchronize:
        if any(before.values()):
            raise RuntimeError("Native requests must retire before target-only device drain")
        # The actual worker owns the device and asynchronous tail.
        import torch

        torch.npu.synchronize(worker.device)
    after = counts()
    if synchronize and any(after.values()):
        raise RuntimeError("Native state changed across the target-only idle device drain")
    # Read the initialized pool and allocated history shape, never requested
    # model/scheduler limits or num_gpu_blocks_override. Shape is host metadata.
    history = getattr(getattr(runner.req_states, "all_token_ids", None), "gpu", None)
    shape = getattr(history, "shape", ()) or ()
    resources = dict(
        num_blocks=getattr(getattr(runner, "kv_cache_config", None), "num_blocks", None),
        max_num_seqs=shape[0] if len(shape) == 2 else None,
        max_model_len=shape[1] if len(shape) == 2 else None,
    )
    resources = {key: value if type(value) is int and value > 0 else None for key, value in resources.items()}
    return dict(
        rank=worker.rank,
        device=str(worker.device),
        execution_mode="target-only",
        resource_limits=resources,
        resource_limits_basis="Initialized KV pool and allocated request-history shape; not requested overrides",
        speculative_enabled=False,
        amtb="OFF",
        profile=None,
        calibration_identity=None,
        calibration_identity_error=None,
        physical_capacity=None,
        native_state_slots=None,
        H=None,
        pool=None,
        child_topk=None,
        eager=bool(runner.model_config.enforce_eager),
        target_graphs=len(runner.cudagraph_manager.graphs),
        tree_graphs=0,
        failed=False,
        synchronize_calls=int(synchronize),
        native_idle_before_synchronize=not any(before.values()),
        native_idle_after_synchronize=not any(after.values()),
        counts=after,
        counters=runner.tree_runtime_counters.snapshot(),
        proposal_r_budget_histogram={},
        prefill_proposal_r_budget_histogram={},
        decode_proposal_r_budget_histogram={},
        cohort_index=None,
        continuous_lifecycle=None,
        loaded_runner_source=runner.execute_model.__func__.__code__.co_filename,
        loaded_sampler_source=runner.sample.__func__.__code__.co_filename,
        loaded_handler_source=type(handler).discard.__code__.co_filename,
    )
