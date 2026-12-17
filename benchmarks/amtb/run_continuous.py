#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Continuous CSV replay on the pinned synchronous tree runtime; OFF by default."""

import argparse
import importlib.util
import json
import queue
import sys
import time
from pathlib import Path

# Bind the complete package before any third-party module can initialize CANN.
if "--run" in sys.argv[1:]:
    from custom_op_runtime import prepare_custom_op_environment

    prepare_custom_op_environment()

import run_columnmap as common  # noqa: E402


def load_requests(path):
    rows = common.read(path)
    common.require(type(rows) is list and rows, "Nonempty request list required")
    common.require(len({r["group"] for r in rows}) == len(rows), "Request IDs must be unique")
    gsm_rows = ["question_sha256" in row for row in rows]
    common.require(all(gsm_rows) or not any(gsm_rows), "Do not mix GSM8K and CSV runtime inputs")
    if all(gsm_rows):
        common.oracle_module("gsm8k_adapter.py").validate_service_inputs(rows)
        return rows
    oracle = common.oracle_module()
    for row in rows:
        common.require(row["sampling"]["temperature"] == 0, "Greedy inputs required")
        common.require(oracle.expected_csv(row["text"]) == oracle.expected_split(row["text"]), "Invalid CSV input")
    return rows


def arrival_times(path, rows):
    plan = common.read(path)
    common.require(type(plan) is list and len(plan) == len(rows), "One arrival per request required")
    common.require([r["group"] for r in rows] == [r["group"] for r in plan], "Arrival order must match inputs")
    times = [r["at_s"] for r in plan]
    common.require(
        all(type(t) in (int, float) and 0 <= t < float("inf") for t in times) and times == sorted(times),
        "Finite, nonnegative, monotone external arrival times required",
    )
    return times


def load_plan(args):
    """One engine may run several isolated calibration load conditions."""
    if not args.load_plan:
        common.require(args.requests, "--requests or --load-plan required")
        specs = [
            {"label": "default", "requests": args.requests, "concurrency": args.concurrency, "arrivals": args.arrivals}
        ]
        base = Path.cwd()
    else:
        common.require(not args.requests and not args.arrivals, "Load plan owns request and arrival paths")
        specs, base = common.read(args.load_plan), Path(args.load_plan).resolve().parent
    common.require(type(specs) is list and specs, "Nonempty load plan required")
    common.require(len({s["label"] for s in specs}) == len(specs), "Unique load band labels required")
    plans = []
    for spec in specs:
        common.require(isinstance(spec["label"], str) and spec["label"], "Nonempty load band label required")
        concurrency = spec["concurrency"]
        common.require(type(concurrency) is int and 1 <= concurrency <= args.max_num_seqs, "Invalid concurrency")
        path = (base / spec["requests"]).resolve()
        rows = load_requests(path)
        arrival = (base / spec["arrivals"]).resolve() if spec.get("arrivals") else None
        plans.append(
            {
                "label": spec["label"],
                "rows": rows,
                "concurrency": concurrency,
                "arrivals": arrival_times(arrival, rows) if arrival else None,
                "request_file": str(path),
                "request_file_sha256": common.digest(path),
                "arrival_file": str(arrival) if arrival else None,
                "arrival_file_sha256": common.digest(arrival) if arrival else None,
            }
        )
    return plans


def wait_for_output(engine, timeout):
    """Wait on the existing frontend queue, without blocking timed arrivals.

    Only the benchmark thread consumes this pinned SyncMPClient queue. The
    model scheduler runs independently. No NPU poll, RPC or device sync occurs.
    """
    outputs = getattr(engine.engine_core, "outputs_queue", None)
    common.require(isinstance(outputs, queue.Queue), "Open arrivals require the pinned SyncMPClient")
    with outputs.not_empty:
        return outputs.not_empty.wait_for(lambda: bool(outputs.queue), timeout)


def run_service(
    llm,
    tokenizer,
    sampling_class,
    rows,
    *,
    label,
    concurrency,
    arrivals=None,
    timeout_s=600,
    service_sink=None,
    status_rpc=common.RPC,
    injection_window=None,
):
    common.require(
        injection_window is None or type(injection_window) in (int, float) and 0 < injection_window < timeout_s,
        "Injection window must be finite, positive and below the complete-service timeout",
    )
    common.require(not llm.llm_engine.has_unfinished_requests(), "A service must start after native retirement")
    service = {"label": label, "requests": [], "completed": False, "mode": "open" if arrivals else "closed"}
    window = None if injection_window is None else {"duration_s": injection_window, "ended": False}
    if window is not None:
        service["injection_window"] = window
    if service_sink is not None:
        service_sink.append(service)
    before = llm.collective_rpc(status_rpc, timeout=30, kwargs={"synchronize": False})
    service["runtime_before_by_TP"] = before
    engine, live, next_index = llm.llm_engine, {}, 0
    external_to_record, outputs_by_group = {}, {}
    start = time.perf_counter()

    def close_window(elapsed):
        if window is None or window["ended"] or elapsed < injection_window:
            return
        pending = rows[next_index:]
        window.update(
            ended=True,
            cutoff_observed_s=elapsed,
            cutoff_observation_delay_s=elapsed - injection_window,
            accepted_requests=next_index,
            completed_requests=sum(r.get("finished_s", float("inf")) < injection_window for r in service["requests"]),
            client_outstanding_ids=sorted(live),
            not_injected_groups=[r["group"] for r in pending],
            due_not_injected_groups=[
                r["group"]
                for index, r in enumerate(pending, next_index)
                if arrivals is None or arrivals[index] < injection_window
            ],
            future_arrival_groups=[
                r["group"]
                for index, r in enumerate(pending, next_index)
                if arrivals is not None and arrivals[index] >= injection_window
            ],
            source_exhausted=not pending,
            chunk_visible_returned_token_ids_including_terminal=sum(
                len(r.get("window_visible_token_ids", ())) for r in service["requests"]
            ),
        )

    try:
        while next_index < len(rows) or live or window is not None and not window["ended"]:
            elapsed = time.perf_counter() - start
            common.require(elapsed <= timeout_s, "Service timed out; preserve all outstanding requests")
            close_window(elapsed)
            if window is not None and window["ended"] and not live:
                break
            while next_index < len(rows) and (window is None or not window["ended"]):
                if window is not None:
                    close_window(time.perf_counter() - start)
                    if window["ended"]:
                        break
                if arrivals is None:
                    if len(live) >= concurrency:
                        break
                    scheduled = elapsed
                else:
                    scheduled = arrivals[next_index]
                    if scheduled > time.perf_counter() - start:
                        break
                row = rows[next_index]
                request_id = f"{label}/{row['group']}"
                record = {
                    "group": row["group"],
                    "external_id": request_id,
                    "scheduled_arrival_s": scheduled,
                    "client_live_at_enqueue": sorted(live),
                }
                common.require(
                    time.perf_counter() - start <= timeout_s,
                    "Service timed out; preserve all outstanding requests",
                )
                service["requests"].append(record)
                # Rendering and native input processing are inside the service clock.
                prompt = {"prompt_token_ids": common.render(tokenizer, row)}
                record["rendered_input_ids"] = prompt["prompt_token_ids"]
                params = sampling_class(temperature=0, max_tokens=row["sampling"]["max_tokens"])
                enqueue_started = time.perf_counter() - start
                if enqueue_started > timeout_s:
                    service["requests"].pop()
                    raise ValueError("Service timed out; preserve all outstanding requests")
                if window is not None:
                    # Injection is decided at add_request call start, never after a slow render.
                    record["enqueue_started_s"] = enqueue_started
                    if record["enqueue_started_s"] >= injection_window:
                        service["requests"].pop()  # Rendered work was never accepted by the engine.
                        close_window(record["enqueue_started_s"])
                        break
                internal_id = engine.add_request(request_id, prompt, params)
                record.update(internal_id=internal_id, enqueue_s=time.perf_counter() - start)
                record["ingress_delay_s"] = record["enqueue_s"] - scheduled
                live[request_id] = row["group"]
                external_to_record[request_id] = record
                next_index += 1
            if window is not None:
                close_window(time.perf_counter() - start)
            if not live:
                if window is not None and not window["ended"]:
                    wake = injection_window
                    if arrivals is not None and next_index < len(rows):
                        wake = min(wake, arrivals[next_index])
                    time.sleep(max(0, min(wake - (time.perf_counter() - start), 0.05)))
                elif window is None and next_index < len(rows):
                    time.sleep(max(0, min(arrivals[next_index] - (time.perf_counter() - start), 0.05)))
                continue
            # A blocking step must not outlive either the next external arrival
            # or the service deadline, including after the final arrival.
            delay = max(0, timeout_s - (time.perf_counter() - start))
            if window is not None and not window["ended"]:
                delay = min(delay, max(0, injection_window - (time.perf_counter() - start)))
            if arrivals is not None and next_index < len(rows) and (window is None or not window["ended"]):
                delay = min(delay, max(0, arrivals[next_index] - (time.perf_counter() - start)))
            if not wait_for_output(engine, delay):
                continue
            for output in engine.step():
                rid = output.request_id
                common.require(rid in live, "Unknown or repeated output ownership")
                record = external_to_record[rid]
                now = time.perf_counter() - start
                if window is not None:
                    close_window(now)
                    if now < injection_window:
                        common.require(len(output.outputs) == 1, "One cumulative greedy chunk required")
                        visible = list(output.outputs[0].token_ids)
                        previous = record.get("window_visible_token_ids", [])
                        common.require(visible[: len(previous)] == previous, "Cumulative chunk token history changed")
                        record["window_visible_token_ids"] = visible
                record.setdefault("first_chunk_s", now)
                # Chunk delivery is observed; this does not claim per-token ITL.
                record["chunks"] = record.get("chunks", 0) + 1
                if output.finished:
                    record["finished_s"] = now
                    record["latency_s"] = now - record["enqueue_s"]
                    record["arrival_latency_s"] = now - record["scheduled_arrival_s"]
                    record["output"] = common.returned_request(output)
                    common.require(len(output.outputs) == 1, "One greedy completion required")
                    outputs_by_group[live[rid]] = record["output"]
                    del live[rid]
        service["client_all_delivered_s"] = time.perf_counter() - start
        if window is not None:
            service["client_all_delivered_s"] = max((r["finished_s"] for r in service["requests"]), default=0)
        service["retirement"] = common.retire(llm, rpc=status_rpc)
        service["counter_deltas_by_TP"] = common.counter_delta(before, service["retirement"]["both_TP_drain"])
        expected = len(rows) if window is None else next_index
        common.require(len(outputs_by_group) == expected, "The complete accepted request set must finish")
        service["completed"] = True
        return service
    finally:
        service["complete_hot_wall_s"] = time.perf_counter() - start
        service["submitted"] = next_index
        service["client_outstanding_ids"] = sorted(live)
        service["not_submitted_groups"] = [r["group"] for r in rows[next_index:]]
        if window is not None and service["completed"]:
            window["accepted_set_complete_wall_s"] = service["complete_hot_wall_s"]
            window["post_window_complete_drain_s"] = max(0, service["complete_hot_wall_s"] - injection_window)


def qualify_service(service, rows, eos_ids, reference):
    """Offline output checks; successful completion alone is insufficient."""
    common.require(service["completed"], "Incomplete services cannot qualify")
    by_group, oracle = {r["group"]: r for r in rows}, common.oracle_module()
    gsm_rows = ["question_sha256" in row for row in rows]
    common.require(all(gsm_rows) or not any(gsm_rows), "Mixed workload cannot qualify")
    is_gsm = all(gsm_rows)
    if is_gsm:
        service["workload_identity"] = common.oracle_module("gsm8k_adapter.py").validate_service_inputs(rows)
    window = service.get("injection_window")
    expected = rows if window is None else rows[: service["submitted"]]
    common.require({r["group"] for r in service["requests"]} == {r["group"] for r in expected}, "Request set changed")
    if window is not None:
        common.require(window["ended"], "Injection window did not finish")
        common.require(
            service["not_submitted_groups"] == [r["group"] for r in rows[service["submitted"] :]],
            "Uninjected request set changed",
        )
    for record in service["requests"]:
        output, row = record["output"], by_group[record["group"]]
        common.require(output["finished"] and len(output["outputs"]) == 1, "One finished greedy output required")
        common.require(output["input_token_ids"] == record["rendered_input_ids"], "Input IDs changed")
        answer = output["outputs"][0]
        ids = answer["output_token_ids"]
        common.require(ids and all(type(t) is int and t >= 0 for t in ids), "Complete token IDs required")
        common.require(answer["finish_reason"] == "stop", "Truncation or failure cannot qualify")
        common.require(answer["stop_reason"] is None or answer["stop_reason"] in eos_ids, "Unexpected stop reason")
        terminal = next((i for i, token in enumerate(ids) if token in eos_ids), None)
        common.require(not is_gsm or terminal is not None, "Complete GSM output requires a terminal EOS")
        common.require(terminal is None or terminal == len(ids) - 1, "Output continues beyond EOS")
        common.require(len(ids) <= row["sampling"]["max_tokens"], "Output exceeds the frozen cap")
        record["output_tokens_before_terminal"] = len(ids) if terminal is None else terminal
        if window is not None:
            visible = record.get("window_visible_token_ids", [])
            common.require(ids[: len(visible)] == visible, "Window chunk is not a cumulative final-output prefix")
            record["window_visible_output_tokens"] = min(len(visible), record["output_tokens_before_terminal"])
        if is_gsm:
            # Equal complete greedy output is the systems contract. A shared
            # mathematically wrong answer stays in the full performance work.
            record["mathematical_accuracy_evaluated"] = False
        else:
            record["oracle"] = oracle.grade(row["text"], answer["text"])
            common.require(record["oracle"]["passed"], "Exact CSV transformation failed")
        signature = {k: answer[k] for k in ("output_token_ids", "text", "finish_reason", "stop_reason")}
        key = tuple(record["rendered_input_ids"])
        common.require(key not in reference or reference[key] == signature, "Same-input greedy output differs")
        reference[key] = signature
    if window is not None:
        window["chunk_visible_output_tokens"] = sum(r["window_visible_output_tokens"] for r in service["requests"])


def summarize(service):
    completed = [r for r in service["requests"] if "output" in r]
    tokens = sum(r["output_tokens_before_terminal"] for r in completed)
    returned_ids = sum(len(r["output"]["outputs"][0]["output_token_ids"]) for r in completed)
    by_id = {r["external_id"]: r for r in completed}
    overlap = []
    for new in completed:
        for old_id in new["client_live_at_enqueue"]:
            old = by_id.get(old_id)
            if old and new.get("first_chunk_s", float("inf")) < old["finished_s"]:
                overlap.append({"new": new["group"], "old": old["group"]})
    summary = {
        "label": service["label"],
        "completed": service["completed"],
        "request_count": len(completed),
        "output_tokens": tokens,
        "returned_token_ids_including_terminal": returned_ids,
        "complete_hot_wall_s": service["complete_hot_wall_s"],
        "token_per_s": tokens / service["complete_hot_wall_s"],
        "overlap_pairs_from_ordered_client_chunks": overlap,
        "max_ingress_delay_s": max((r["ingress_delay_s"] for r in completed), default=None),
    }
    if "injection_window" in service:
        summary["injection_window"] = dict(service["injection_window"])
        summary["injection_window"]["chunk_visible_token_per_s"] = (
            service["injection_window"]["chunk_visible_output_tokens"] / service["injection_window"]["duration_s"]
        )
    return summary


def decoding_options(args, config):
    """Keep the auxiliary AR reference genuinely free of drafter/tree state."""
    mode = getattr(args, "target_numerics", "native")
    common_numerics = {} if mode == "native" else {"target_numerics": mode}
    log_path = getattr(args, "ascend_log_path", None)
    if log_path is not None:
        common.require(Path(log_path).is_absolute(), "Ascend log path must be absolute")
        common_numerics["ascend_log_path"] = log_path
    if args.target_only:
        common.require(
            args.amtb == "OFF"
            and args.fixed_budget is None
            and not args.calibration_profile
            and args.hard_budget_cap is None
            and getattr(args, "tree_backend", "megatree") == "megatree",
            "Target-only decoding cannot enable tree controls",
        )
        return {"speculative_config": None, "additional_config": common_numerics}
    return {
        "per_request_spec_decode_metrics": "detailed",
        "speculative_config": {
            "method": "dflash",
            "model": args.draft,
            "num_speculative_tokens": 15,
            "enforce_eager": True,
        },
        "additional_config": dict(common_numerics, tree_spec_config=config),
    }


def cache_options(args, tree_config=None):
    """Reuse a calibrated ON pool unless the user supplies an explicit limit.

    OFF, target-only and uncalibrated starts retain their native pool behavior.
    Reusing a profile's pool is not a new natural-capacity optimization. Native
    profiling still rejects an override beyond either worker's safe memory,
    and the worker still checks the complete calibration identity.
    """
    blocks = getattr(args, "num_gpu_blocks", None)
    if (
        blocks is None
        and getattr(args, "amtb", "OFF") == "ON"
        and not getattr(args, "target_only", False)
        and getattr(args, "calibration_profile", None)
    ):
        profile = (
            common.read(args.calibration_profile)
            if tree_config is None
            else tree_config.get("amtb_calibration_profile")
        )
        identity = profile.get("identity") if isinstance(profile, dict) else None
        limits = identity.get("resource_limits") if isinstance(identity, dict) else None
        blocks = limits.get("num_blocks") if isinstance(limits, dict) else None
        common.require(
            type(blocks) is int and blocks > 0,
            "Calibration profile must declare a positive integer num_blocks for native pool reuse",
        )
    common.require(blocks is None or type(blocks) is int and blocks > 0, "Positive integer state-pool limit required")
    return {} if blocks is None else {"num_gpu_blocks_override": blocks}


def backend_module():
    # Reuse the source-local host reducer loader even when imported by a test
    # without the benchmark directory on sys.path. This imports no NPU module.
    return common.oracle_module("calibrate_budgets.py").calibration_module()


def tree_configuration(args):
    """Resolve one real backend before construction; OFF retains native MegaTree."""
    common.require(
        args.amtb != "OFF" or args.hard_budget_cap is None or args.native_budget <= args.hard_budget_cap,
        "Native OFF budget exceeds --hard-budget-cap; set an explicit legal --native-budget",
    )
    backend = backend_module().tree_backend(getattr(args, "tree_backend", "megatree"))
    # Merely passing an AMTB profile changes MegaTree's child competition to
    # common Top64 even when AMTB is OFF. Native references must keep their
    # actual selector; controlled common-pool comparisons opt in explicitly.
    common_candidates = getattr(args, "native_selector", "native") == "common_top64"
    config = dict(
        budget=args.native_budget,
        candidate_size=64,
        backend=backend.name,
        amtb=args.amtb,
        amtb_profile=args.amtb_profile if args.amtb == "ON" or common_candidates else None,
    )
    fixed_nodes = args.amtb_profile in ("fixed_nodes24_v1", "fixed_nodes15_v1")
    selector = getattr(args, "node_selector", None)
    if selector is None:
        selector = "history_direct_v1" if fixed_nodes and args.amtb == "ON" else "native"
    config["amtb_node_selector"] = selector
    common.require(
        not getattr(args, "target_only", False) or (selector == "native" and not fixed_nodes),
        "Node selection requires a tree target, not target-only",
    )
    if selector in ("conditional_execution_identity_v1"):
        common.require(
            args.amtb == "ON" and fixed_nodes,
            "Conditional node execution requires a matching fixed N15/C15 or N24/C24 profile",
        )
    if selector == "history_pair15_v1":
        common.require(args.amtb == "ON" and args.amtb_profile == "fixed_nodes15_v1", "Gate requires fixed N15 ON")
    if selector == "history_direct_v1" and not fixed_nodes:
        common.require(False, "History selection requires a matching fixed-node C15/N15 or C24/N24 profile")
    if fixed_nodes:
        profile_path = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2/spec_decode/tree/node_profile.py"
        spec = importlib.util.spec_from_file_location("_amtb_fixed_nodes_profile", profile_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Include actions before validating; unsupported controls fail before load.
        module.validate_fixed_node_profile(
            dict(
                config,
                amtb_fixed_budget=args.fixed_budget,
                amtb_max_budget=args.hard_budget_cap,
                amtb_calibration_profile=args.calibration_profile,
                amtb_live_reclaim=bool(getattr(args, "live_reclaim", False)),
            )
        )
    if backend.experimental:
        caps = backend.capabilities(args.native_budget)
        common.require(
            args.amtb == "ON" and args.amtb_profile == "continuous_v2",
            "Experimental binary BFS requires continuous AMTB ON; OFF stays native MegaTree",
        )
        if args.fixed_budget is not None:
            caps.plan(args.fixed_budget)
    if args.fixed_budget is not None:
        config["amtb_fixed_budget"] = args.fixed_budget
    if args.calibration_profile:
        config["amtb_calibration_profile"] = common.read(args.calibration_profile)
        config["amtb_live_reclaim"] = config["amtb_calibration_profile"]["identity"]["resource_limits"].get(
            "live_reclaim_enabled", False
        )
    if getattr(args, "live_reclaim", False):
        config["amtb_live_reclaim"] = True
    if args.hard_budget_cap is not None:
        config["amtb_max_budget"] = args.hard_budget_cap
    return config


def backend_source_files():
    """Audit the same checkout's supported builders in every tree arm.

    The actually loaded builder is still audited separately. An unexpected
    worker source therefore remains an additional file, not a substituted one.
    """
    tree = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2/spec_decode/tree"
    return tuple(tree / backend.builder_source for backend in backend_module().TREE_BACKENDS)


def execute(args):
    from vllm import LLM, SamplingParams

    common.require(
        args.model and (args.draft or args.target_only) and args.output, "Explicit model, data, output required"
    )
    common.require(0 < args.timeout < float("inf"), "Finite positive service timeout required")
    common.require(
        args.injection_window is None or 0 < args.injection_window < args.timeout,
        "Injection window must be finite, positive and below --timeout",
    )
    plans = load_plan(args)
    warm_rows = load_requests(args.warmup_file) if args.warmup_file else plans[0]["rows"]
    common.require(1 <= args.warmup_requests <= len(warm_rows), "Nonempty warmup required")
    common.require(args.repeats >= 1, "Positive repeat count required")
    out = Path(args.output)
    common.require(not out.exists(), "Fresh output directory required")
    out.mkdir(parents=True)
    raw = {
        "schema": "continuous-tree-raw-v2",
        "quality_qualified": False,
        "args": vars(args),
        "services": [],
        "warmup_services": [],
    }
    raw["execution_mode"] = "target-only" if args.target_only else "tree"
    status_rpc = "target_only_status" if args.target_only else common.RPC
    # OFF uses the requested native default; it is not silently changed to48.
    preparation = time.perf_counter()
    config = tree_configuration(args)
    populations = [plan["rows"] for plan in plans] + [warm_rows[: args.warmup_requests]]
    workload_kinds = {"gsm8k" if "question_sha256" in population[0] else "csv" for population in populations}
    common.require(len(workload_kinds) == 1, "Warmup and every complete service must share a workload")
    if workload_kinds == {"gsm8k"}:
        adapter = common.oracle_module("gsm8k_adapter.py")
        contracts = [adapter.validate_service_inputs(population) for population in populations]
        common.require(
            len({(item["template"], item["max_tokens"]) for item in contracts}) == 1,
            "Warmup and complete GSM8K services must share one template and cap",
        )
        config["amtb_workload_scope"] = contracts[0]["profile_scope"]
        raw["workload_identity"] = contracts[0]
    pool_options = cache_options(args, config)
    raw["state_pool_configuration"] = {
        "source": (
            "explicit" if getattr(args, "num_gpu_blocks", None) is not None else "profile" if pool_options else "native"
        ),
        "user_num_gpu_blocks": getattr(args, "num_gpu_blocks", None),
        "num_gpu_blocks_override": pool_options.get("num_gpu_blocks_override"),
    }
    decoding = decoding_options(args, config)
    # Keep each fresh service's writable observability state inside its output.
    private = dict(
        runtime_config_path=str(out.resolve() / "observability/config/runtime_config.json"),
        runtime_report_dir=str(out.resolve() / "observability/report"),
        runtime_config_hot_reload=False,
    )
    decoding["additional_config"].update(private)
    raw["private_observability"] = private
    raw["deployment_configuration_prepare_s"] = time.perf_counter() - preparation
    cold = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.context,
        max_num_batched_tokens=args.context,
        gpu_memory_utilization=0.85,
        seed=42,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        **pool_options,
        **decoding,
    )
    raw["cold_load_and_ready_s"] = time.perf_counter() - cold
    try:
        if getattr(args, "target_numerics", "native") != "native":
            binding_start = time.perf_counter()
            bindings = llm.collective_rpc("common_numerics_status", timeout=90)
            role = "AR" if args.target_only else f"TREE{config['budget']}"
            common.oracle_module("reproduce_gsm_numerics.py").check_binding(bindings, role, args.target_numerics)
            raw["common_numerics_bindings"] = bindings
            raw["common_numerics_binding_wall_s"] = time.perf_counter() - binding_start
        identity_start = time.perf_counter()
        identity_kwargs = {"synchronize": False}
        if not args.target_only:
            identity_kwargs["deployment_identity"] = True
        loaded = llm.collective_rpc(status_rpc, timeout=30, kwargs=identity_kwargs)
        raw["worker_identity_rpc_wall_s"] = time.perf_counter() - identity_start
        raw["loaded_worker_identity"] = loaded
        if not args.target_only:
            backend = backend_module().tree_backend(args.tree_backend)
            for worker in loaded:
                backend.validate_worker(worker)
                common.require(
                    worker.get("amtb") == config["amtb"]
                    and worker.get("profile") == config["amtb_profile"]
                    and worker.get("physical_capacity") == config["budget"],
                    "Actual worker tree mode/layout differs from the requested reference",
                )
        source_keys = (
            ("loaded_runner_source", "loaded_sampler_source", "loaded_handler_source")
            if args.target_only
            else ("loaded_speculator_source", "loaded_builder_source", "loaded_handler_source")
        )
        raw["loaded_source_identity"] = common.source_identity(
            loaded, source_keys=source_keys, additional_files=() if args.target_only else backend_source_files()
        )
        tokenizer = llm.get_tokenizer()
        eos_identity = {
            "renderer": llm.renderer.get_eos_token_id(),
            "generation_config": llm.input_processor.generation_config_fields.get("eos_token_id"),
        }
        eos_ids = set()
        for value in eos_identity.values():
            eos_ids.update([] if value is None else ([value] if type(value) is int else value))
        common.require(eos_ids and all(type(t) is int and t >= 0 for t in eos_ids), "Actual EOS IDs required")
        raw["eos_identity"] = dict(eos_identity, effective_ids=sorted(eos_ids))
        raw["load_plan"] = [{k: v for k, v in p.items() if k != "rows"} for p in plans]
        reference = {}
        warm = run_service(
            llm,
            tokenizer,
            SamplingParams,
            warm_rows[: args.warmup_requests],
            label="warm",
            concurrency=min(args.concurrency, args.max_num_seqs),
            service_sink=raw["warmup_services"],
            status_rpc=status_rpc,
        )
        raw["warmup"] = warm
        qualify_service(warm, warm_rows[: args.warmup_requests], eos_ids, reference)
        common.write_json(out / "raw_results.json", raw)
        for repeat in range(args.repeats):
            for plan in plans:
                service = run_service(
                    llm,
                    tokenizer,
                    SamplingParams,
                    plan["rows"],
                    label=f"measure_{repeat}/{plan['label']}",
                    concurrency=plan["concurrency"],
                    arrivals=plan["arrivals"],
                    timeout_s=args.timeout,
                    service_sink=raw["services"],
                    status_rpc=status_rpc,
                    injection_window=args.injection_window,
                )
                service.update(band=plan["label"], repeat=repeat, request_file_sha256=plan["request_file_sha256"])
                # Offline correctness is not part of per-request production execution.
                qualify_service(service, plan["rows"], eos_ids, reference)
                common.write_json(out / "raw_results.json", raw)
        raw["summaries"] = [summarize(s) for s in raw["services"]]
        raw["intra_arm_output_checks_passed"] = True
        common.write_json(out / "raw_results.json", raw)
        print(json.dumps(raw["summaries"]))
    finally:
        common.write_json(out / "raw_results.json", raw)
        llm.llm_engine.engine_core.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Load a model and execute; absent means print a plan")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--requests")
    parser.add_argument("--load-plan", help="Calibration list of {label, requests, concurrency, arrivals?}")
    parser.add_argument("--output")
    parser.add_argument("--ascend-log-path", help="Explicit absolute directory for model process logs")
    parser.add_argument("--amtb", choices=("OFF", "ON"), default="OFF")
    parser.add_argument(
        "--target-numerics",
        choices=(
            "native",
            "qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4",
            "qwen3_5_fixed64_ba16_norm16_qs1_ref_v5",
            "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6",
        ),
        default="native",
        help="Common Target numerical implementation, shared by OFF and ON",
    )
    parser.add_argument(
        "--live-reclaim", action="store_true", help="Internal: bind fixed calibration to live-reclaim enable identity"
    )
    parser.add_argument(
        "--tree-backend",
        choices=tuple(backend.name for backend in backend_module().TREE_BACKENDS),
        default="megatree",
        help="Experimental binary BFS has no device/performance qualification until separately validated",
    )
    parser.add_argument("--target-only", action="store_true", help="Auxiliary AR reference; no drafter or tree")
    parser.add_argument("--amtb-profile", default="continuous_v2", help="Must match an actually implemented controller")
    parser.add_argument(
        "--native-selector",
        choices=("native", "common_top64"),
        default="native",
        help="OFF reference selector: native defaults, or explicit common-Top64 mechanism control",
    )
    parser.add_argument("--native-budget", type=int, choices=(15, 24, 32, 48), default=48)
    parser.add_argument(
        "--node-selector",
        choices=("native", "history_direct_v1", "history_pair15_v1", "conditional_execution_identity_v1"),
        help="Internal node ablation; fixed_nodes15_v1 or fixed_nodes24_v1 ON defaults to history",
    )
    parser.add_argument(
        "--fixed-budget", type=int, choices=(15, 24, 32, 48), help="Internal continuous-controller ablation"
    )
    parser.add_argument(
        "--calibration-profile", help="Generated profile JSON, checked against the actual worker identity"
    )
    parser.add_argument("--hard-budget-cap", type=int, choices=(15, 24, 32, 48), help="Explicit customer upper limit")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument(
        "--num-gpu-blocks", type=int, help="Identical state-pool limit for all arms; requires the pinned pool-cap patch"
    )
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--arrivals", help="Open-loop list of {group, at_s}; otherwise closed-loop immediate replacement"
    )
    parser.add_argument("--warmup-requests", type=int, default=8)
    parser.add_argument(
        "--warmup-file", help="Separate warmup input population; otherwise reuse input tasks transparently"
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--injection-window",
        type=float,
        help="Stop new enqueues after this many seconds, then drain; must be below --timeout",
    )
    args = parser.parse_args(argv)
    if not args.run:
        print(json.dumps({"model_loaded": False, "plan": vars(args)}))
        return
    execute(args)


if __name__ == "__main__":
    main()
