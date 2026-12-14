# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small host counters and an explicit native idle/drain RPC for tree runs."""

import inspect
import time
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
        self.target_budget_histogram: dict[str, int] = {}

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
        counts = getattr(batch, "num_draft_tokens_per_req", None)
        for index in range(batch.num_reqs):
            count = 0 if counts is None else int(counts[index])
            key = f"{batch.num_reqs}/{count}"
            self.target_budget_histogram[key] = self.target_budget_histogram.get(key, 0) + 1

    def snapshot(self) -> dict:
        return dict(
            target_forwards=self.target_forwards,
            prefill_forwards=self.prefill_forwards,
            logical_query_rows=self.logical_query_rows,
            physical_query_rows=self.physical_query_rows,
            target_request_rows=self.target_request_rows,
            physical_request_rows=self.physical_request_rows,
            target_r_histogram=dict(self.target_r_histogram),
            target_budget_histogram=dict(self.target_budget_histogram),
        )


def read_cache_geometry(worker):
    runner = worker.model_runner
    handler = runner.draft_tokens_handler
    controller = getattr(runner.speculator, "adaptive_budget", None)
    if (
        runner.req_states.req_id_to_index
        or getattr(handler, "_pending_counts", {})
        or getattr(handler, "_draft_tokens_by_req", {})
        or controller is not None
        and (controller.active is not None or controller.completed is not None)
    ):
        raise RuntimeError("Cache geometry must be captured idle, before request admission")
    config = runner.kv_cache_config
    tensors = [
        dict(
            size_bytes=int(t.size),
            layers=list(t.layers),
            layer_stride_bytes=int(t.layer_stride),
            block_stride_bytes=int(t.block_stride),
            offset_bytes=int(t.offset),
            host_resident=bool(t.host_resident),
        )
        for t in config.kv_cache_tensors
    ]

    def spec_geometry(spec):
        row = dict(
            spec_type=type(spec).__name__,
            page_size_bytes=int(spec.page_size_bytes),
            block_size=int(spec.block_size),
            is_draft=bool(getattr(spec, "is_draft", False)),
        )
        for name in (
            "num_kv_heads",
            "head_size",
            "state_alignment",
            "page_size_padded",
            "num_speculative_blocks",
            "num_prefill_checkpoint_blocks",
            "tp_replicated",
        ):
            value = getattr(spec, name, None)
            if value is not None:
                row[name] = value
        if hasattr(spec, "shapes"):
            row["state_shapes"] = [list(s) for s in spec.shapes]
        if hasattr(spec, "dtypes"):
            row["state_dtypes"] = [str(d) for d in spec.dtypes]
        if hasattr(spec, "kv_cache_specs"):
            row["per_layer_specs"] = {name: spec_geometry(child) for name, child in spec.kv_cache_specs.items()}
        return row

    groups = [
        dict(
            layer_names=list(g.layer_names),
            geometry=spec_geometry(g.kv_cache_spec),
            host_resident=bool(g.host_resident),
        )
        for g in config.kv_cache_groups
    ]
    allocations, seen, views = [], {}, []
    for cache in runner.kv_caches:
        storage = cache.untyped_storage()
        key = (str(cache.device), int(storage.data_ptr()), int(storage.nbytes()))
        index = seen.get(key)
        if index is None:
            index = len(allocations)
            seen[key] = index
            allocations.append(dict(allocation=index, device=str(cache.device), bytes=int(storage.nbytes())))
        views.append(
            dict(
                allocation=index,
                shape=list(cache.shape),
                stride=list(cache.stride()),
                dtype=str(cache.dtype),
                storage_offset_elements=int(cache.storage_offset()),
                visible_elements=int(cache.numel()),
                element_bytes=int(cache.element_size()),
            )
        )
    if not allocations or not tensors or config.num_blocks <= 0:
        raise RuntimeError("No initialized cache allocation to qualify")
    cache_config = runner.vllm_config.cache_config
    return dict(
        rank=worker.rank,
        physical_capacity=runner.speculator.budget,
        initialized_num_blocks=int(config.num_blocks),
        requested_memory_utilization=float(cache_config.gpu_memory_utilization),
        requested_num_blocks_override=getattr(cache_config, "num_gpu_blocks_override", None),
        configured_tensor_size_sum_bytes=sum(t["size_bytes"] for t in tensors),
        configured_tensor_bytes_may_alias=True,
        actual_unique_storage_bytes=sum(a["bytes"] for a in allocations),
        actual_unique_allocations=allocations,
        actual_cache_views=views,
        configured_cache_tensors=tensors,
        configured_cache_groups=groups,
        cache_layout=getattr(config, "kv_cache_layout", None),
        scope=(
            "Initialized allocation/storage and spec host metadata; unique storage deduplicated, "
            "no tensor readback or synchronization"
        ),
    )


def _prepare_deployment_observability(worker, counts) -> None:
    """Explicit idle startup work; ordinary native service keeps its defaults."""
    if any(counts.values()):
        raise RuntimeError("Discover deployment identity while native state is idle, before warmup")
    runner = worker.model_runner
    if getattr(runner, "tree_runtime_counters", None) is None:
        runner.tree_runtime_counters = TreeRuntimeCounters()
    spec = runner.speculator
    if getattr(spec, "calibration_identity", None) is not None:
        return
    from .runtime_profile import discover_deployment_identity

    started = time.perf_counter()
    try:
        spec.calibration_identity = discover_deployment_identity(
            spec.vllm_config, runner.kv_cache_config, worker.device
        )
        spec.calibration_identity_error = None
    except (OSError, ValueError, RuntimeError) as error:
        spec.calibration_identity_error = str(error)
    finally:
        spec.calibration_identity_prepare_s = time.perf_counter() - started


def tree_speculation_status(worker, *, synchronize: bool = False, deployment_identity: bool = False) -> dict:
    """Called by name on each TP worker; never substitute a client-side drain."""
    from vllm_ascend.ops.stable_attention_cross_request import model_counts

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
    if deployment_identity:
        _prepare_deployment_observability(worker, before)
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
        builder_common_top64=bool(getattr(spec.tree_builder, "common_top64", False)),
        builder_common_child_topk=getattr(spec.tree_builder, "common_child_topk", None)
        or (64 if getattr(spec.tree_builder, "common_top64", False) else None),
        backend_capabilities=(
            None if getattr(spec.tree_builder, "capabilities", None) is None else asdict(spec.tree_builder.capabilities)
        ),
        profile=config.amtb_profile,
        budget_controller_class=None if controller is None else type(controller).__name__,
        live_reclaim_enabled=bool(getattr(config, "amtb_live_reclaim", False)),
        live_reclaim_control_mode=(
            "auto"
            if getattr(config, "amtb_live_reclaim", False) and controller.profile is not None
            else "fixed_calibration"
            if getattr(config, "amtb_live_reclaim", False)
            else "disabled"
        ),
        initialized_cache_geometry=read_cache_geometry(worker) if deployment_identity else None,
        calibration_identity=getattr(spec, "calibration_identity", None),
        calibration_identity_error=getattr(spec, "calibration_identity_error", None),
        calibration_identity_prepare_s=getattr(spec, "calibration_identity_prepare_s", None),
        calibration_profile_load_s=getattr(spec, "calibration_profile_load_s", None),
        physical_capacity=spec.budget,
        native_state_slots=spec.budget + 1,
        H=spec.num_speculative_steps,
        pool=spec.candidate_size,
        child_topk=(getattr(spec.tree_builder, "common_child_topk", None) or 64)
        if config.amtb_profile
        else min(64, max(32, 1 << (spec.budget - 1).bit_length())),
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
        shared_cross_request_tail_counts=model_counts(runner.model),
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
                prefill_budget=controller.initial_budget,
                supported_budgets=controller.supported_budgets,
                physical_capacity=controller.storage_capacity,
                logical_state_slots=controller.storage_capacity + 1,
                current_retained_peaks=dict(controller._live_peaks),
                joined_prefills=controller.joined_prefills,
                slot_reuses=controller.slot_reuses,
                capacity_fallbacks=controller.capacity_fallbacks,
                admission_pressure_proposals=controller.admission_pressure_proposals,
                ordinary_waiting_proposals=controller.ordinary_waiting_proposals,
                upshift_holds=controller.upshift_holds,
                confirmed_upshifts=controller.confirmed_upshifts,
                high_load_holds=controller.high_load_holds,
                confirmed_downshifts=controller.confirmed_downshifts,
                confirmed_default_restores=controller.confirmed_default_restores,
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


def common_numerics_status(worker) -> dict:
    """Read the loaded numerical implementation once, while the worker is idle.

    This named RPC never installs methods, copies device tensors, or runs in
    the proposal path. Shapes, formats and object identities are host metadata.
    """
    import inspect
    import re
    from collections import Counter

    import torch_npu
    import vllm

    import vllm_ascend
    from vllm_ascend.ascend_config import get_ascend_config

    runner = worker.model_runner
    if runner.req_states.req_id_to_index or runner.execute_model_state is not None:
        raise RuntimeError("Read common numerics while the worker is idle")
    model = runner.model
    mode = get_ascend_config().target_numerics
    methods, formats, dtypes = Counter(), Counter(), Counter()
    decoder_tiles, head_tiles = Counter(), Counter()
    apply_sources, norm_sources, attention_sources = set(), set(), set()
    keep_nd = norm_count = norm_marked = attention_count = attention_marked = 0
    for name, module in model.named_modules():
        method, weight = getattr(module, "quant_method", None), getattr(module, "weight", None)
        if (
            (name.startswith("language_model.model.layers.") or name == "language_model.lm_head")
            and method is not None
            and weight is not None
            and weight.ndim == 2
        ):
            methods[type(method).__name__] += 1
            tiles = head_tiles if name == "language_model.lm_head" else decoder_tiles
            tiles[str(getattr(method, "_target_row_tile", None))] += 1
            formats[str(torch_npu.get_npu_format(weight))] += 1
            dtypes[str(weight.dtype)] += 1
            keep_nd += bool(getattr(module, "skip_weight_nz_conversion", False))
            apply_sources.add(inspect.getsourcefile(method.apply))
        if re.fullmatch(
            r"language_model\.model\.(?:layers\.\d+\.(?:input_layernorm|post_attention_layernorm)|norm)", name
        ):
            norm_count += 1
            norm_marked += getattr(module, "_target_numerics", None) == mode
            norm_sources.add(inspect.getsourcefile(module.forward_oot))
        if re.fullmatch(r"language_model\.model\.layers\.\d+\.self_attn\.attn", name):
            attention_count += 1
            attention_marked += getattr(module.impl, "_target_numerics", None) == mode
            attention_sources.add(inspect.getsourcefile(module.impl.forward_impl))
    speculator = getattr(runner, "speculator", None)
    draft = getattr(speculator, "model", None)
    head = model.language_model.lm_head
    draft_fixed_nonhead = []
    if draft is not None:
        draft_fixed_nonhead = [
            name
            for name, module in draft.named_modules()
            if module is not head
            and type(getattr(module, "quant_method", None)).__name__
            in ("FixedRowTargetLinearMethod", "FixedRowTargetHeadMethod")
        ]
    return dict(
        rank=worker.rank,
        numerical_version=mode,
        matrix_count=sum(methods.values()),
        matrix_method_counts=dict(methods),
        decoder_row_tile_counts=dict(decoder_tiles),
        head_row_tile_counts=dict(head_tiles),
        matrix_format_counts=dict(formats),
        matrix_dtype_counts=dict(dtypes),
        matrix_keep_nd_count=keep_nd,
        matrix_apply_sources=sorted(apply_sources, key=str),
        norm_site_count=norm_count,
        marked_norm_site_count=norm_marked,
        norm_forward_sources=sorted(norm_sources, key=str),
        norm_contract=(
            "Native dispatch"
            if mode == "native"
            else "129 marked sites; residual-present branch uses SDK16; residual=None stays native"
        ),
        full_attention_count=attention_count,
        marked_full_attention_count=attention_marked,
        attention_forward_impl_sources=sorted(attention_sources, key=str),
        speculator_is_none=speculator is None,
        actual_shared_head_alias=draft is not None and getattr(draft, "lm_head", None) is head,
        actual_head_method=type(head.quant_method).__name__,
        draft_fixed_nonhead=draft_fixed_nonhead,
        request_slots_before_generation=len(runner.req_states.req_id_to_index),
        actual_budget=None if speculator is None else speculator.budget,
        physical_capacity=None if speculator is None else speculator.tree.tokens.shape[1],
        loaded_sources=dict(core=vllm.__file__, ascend=vllm_ascend.__file__),
        common_attention_workspace_reserve_bytes=getattr(worker, "common_attention_workspace_reserve_bytes", 0),
        status_installs_numerics=False,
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
        loaded_runner_source=inspect.unwrap(runner.execute_model).__code__.co_filename,
        loaded_sampler_source=inspect.unwrap(runner.sample).__code__.co_filename,
        loaded_handler_source=inspect.unwrap(type(handler).discard).__code__.co_filename,
    )
