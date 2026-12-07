# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common single-prefill scheduling for a finite eager comparison.

The one-call driver is extracted from the qualified V36 implementation. Its
two host control sites are supplied as a patch against the pinned vLLM core.
Every measured arm uses this same driver. No queues or KV state are copied.
"""

CONTRACT = "tree-single-complete-prefill-v1"
PROFILE = "finite8_15_32_v1"


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_native_controls(s):
    """Check the actual loaded base, rather than a version or source path."""
    bases = [
        cls
        for cls in type(s).__mro__
        if cls.__module__ == "vllm.v1.core.sched.scheduler" and cls.__name__ == "Scheduler"
    ]
    require(len(bases) == 1, "The native synchronous Scheduler must be loaded")
    body = bases[0].__dict__.get("schedule")
    constants = getattr(getattr(body, "__code__", None), "co_consts", ())
    require(
        "_tree_single_prefill" in constants and "_tree_decode_only" in constants,
        "Loaded vLLM Scheduler lacks the common single-prefill controls",
    )


def validate_scope(s):
    c, v = s.scheduler_config, s.vllm_config
    require(
        c.async_scheduling is False and v.parallel_config.pipeline_parallel_size == 1,
        "Single-prefill commonG requires synchronous PP1",
    )
    require(
        v.model_config.enforce_eager and v.cache_config.enable_prefix_caching is False,
        "Single-prefill commonG requires eager/no prefix cache",
    )
    require(
        c.enable_chunked_prefill is False and c.max_num_batched_tokens == 2048,
        "Single-prefill commonG requires complete-prefill/2048 token budget",
    )
    require(
        getattr(s.policy, "name", None) == "FCFS" and s.cache_aware_window == 0,
        "Single-prefill commonG requires native FCFS without cache-aware reordering",
    )
    require(
        (type(s.waiting).__module__, type(s.waiting).__qualname__)
        == ("vllm.v1.core.sched.request_queue", "FCFSRequestQueue"),
        "Single-prefill commonG requires the actual native FCFS waiting queue",
    )
    require(
        s.connector is None
        and s.ec_connector is None
        and s.aux_output_connector is None
        and getattr(v, "kv_transfer_config", None) is None
        and s.lora_config is None,
        "Connectors, LoRA, and remote KV are outside the single-prefill contract",
    )
    require(
        not s.is_encoder_decoder
        and not s.is_mm_encoder_only
        and s.num_waiting_for_streaming_input == 0
        and not s.kv_holding_waiting
        and not s.async_kv_waiting
        and not s.deferred_waiting,
        "Streaming/multimodal/deferred waiting modes are unsupported",
    )
    require(
        s.dynamic_sd_lookup is None and s.num_spec_tokens == 15 and s.tree_budget in (15, 24, 32, 48),
        "Expected fixed H15, C15/C24/C32/C48 TreeScheduler",
    )
    for r in (*s.running, *s.waiting):
        sampling = r.sampling_params
        require(
            sampling is not None
            and getattr(getattr(sampling, "sampling_type", None), "name", None) == "GREEDY"
            and type(sampling.temperature) in (int, float)
            and sampling.temperature == 0
            and type(sampling.n) is int
            and sampling.n == 1,
            "Finite8 requires actual greedy, temperature-zero single-output requests",
        )
        require(
            not r.has_encoder_inputs
            and not r.resumable
            and not r.use_structured_output
            and not r.num_output_placeholders,
            "Only synchronous text/greedy nonstreaming requests are supported",
        )
    for r in s.running:
        require(not r.is_prefill_chunk, "A resident partial prefill violates complete-prefill commonG")


def execute_once(s, native_body, *, throttle_prefills=False):
    """Host-only control around the one pinned native schedule execution."""
    validate_scope(s)
    state = getattr(s, "_tree_prefill_isolation_state", None)
    if state is None:
        state = dict(
            contract=CONTRACT,
            calls=0,
            isolated_prefills=0,
            zero_admissions=0,
            decode_only_fallbacks=0,
            next_call_decode_only=False,
        )
        s._tree_prefill_isolation_state = state
    require(
        not getattr(s, "_tree_single_prefill", False) and not getattr(s, "_tree_decode_only", False),
        "Nested schedule is unsupported",
    )
    decode_only = state["next_call_decode_only"]
    state["next_call_decode_only"] = False
    isolate = (
        not decode_only
        and bool(s.waiting)
        and len(s.running) < min(s.max_num_active_reqs, s.max_num_running_reqs)
        and getattr(s._pause_state, "name", None) == "UNPAUSED"
    )
    decode_after_prefill = isolate and s._tree_continuous_profile and bool(s.running)
    expected = None
    if isolate:
        head = s.waiting.peek_request()
        require(
            getattr(head.status, "name", None) in ("WAITING", "PREEMPTED") and head.num_computed_tokens == 0,
            "Expected an uncomputed FCFS waiting prefill",
        )
        draft_slots = s.vllm_config.speculative_config.max_num_new_slots_for_drafting
        require(
            0 < head.num_tokens <= min(s.max_num_scheduled_tokens, 2048 - draft_slots),
            "Complete prompt does not fit the frozen prefill token budget",
        )
        expected = (head.request_id, head.num_tokens)
    state["calls"] += 1
    state["decode_only_fallbacks"] += int(decode_only)
    s._tree_single_prefill, s._tree_decode_only = isolate, decode_only
    depth = s.num_spec_tokens
    s.num_spec_tokens = s.tree_budget
    try:
        output = native_body(s, throttle_prefills=throttle_prefills)
    finally:
        s.num_spec_tokens = depth
        s._tree_single_prefill = s._tree_decode_only = False
    output.num_spec_tokens_to_schedule = depth
    if isolate:
        if output.total_num_scheduled_tokens == 0:
            state["zero_admissions"] += 1
            state["next_call_decode_only"] = True
        else:
            require(
                output.num_scheduled_tokens == {expected[0]: expected[1]} and len(output.scheduled_new_reqs) == 1,
                "Single-prefill admission was not one complete native request",
            )
            state["isolated_prefills"] += 1
            # The newcomer may stop on its first token and immediately free its slot.
            state["next_call_decode_only"] = decode_after_prefill
    if decode_only:
        require(not output.scheduled_new_reqs, "Decode fallback admitted an unexpected prefill")
    return output
