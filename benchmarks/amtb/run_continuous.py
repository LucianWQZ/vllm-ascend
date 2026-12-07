#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Continuous CSV replay on the pinned synchronous tree runtime; OFF by default."""

import argparse
import json
import queue
import time
from pathlib import Path

import run_columnmap as common


def load_requests(path):
    rows = common.read(path)
    common.require(type(rows) is list and rows, "Nonempty request list required")
    common.require(len({r["group"] for r in rows}) == len(rows), "Request IDs must be unique")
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
        all(type(t) in (int, float) and 0 <= t < float("inf") for t in times)
        and times == sorted(times),
        "Finite, nonnegative, monotone external arrival times required",
    )
    return times


def wait_for_output(engine, timeout):
    """Wait on the existing frontend queue, without blocking timed arrivals.

    Only the benchmark thread consumes this pinned SyncMPClient queue. The
    model scheduler runs independently. No NPU poll, RPC or device sync occurs.
    """
    outputs = getattr(engine.engine_core, "outputs_queue", None)
    common.require(isinstance(outputs, queue.Queue), "Open arrivals require the pinned SyncMPClient")
    with outputs.not_empty:
        return outputs.not_empty.wait_for(lambda: bool(outputs.queue), timeout)


def run_service(llm, tokenizer, sampling_class, rows, *, label, concurrency, arrivals=None, timeout_s=600,
                service_sink=None):
    common.require(not llm.llm_engine.has_unfinished_requests(), "A service must start after native retirement")
    service = {"label": label, "requests": [], "completed": False, "mode": "open" if arrivals else "closed"}
    if service_sink is not None:
        service_sink.append(service)
    before = llm.collective_rpc(common.RPC, timeout=30, kwargs={"synchronize": False})
    service["runtime_before_by_TP"] = before
    engine, live, next_index = llm.llm_engine, {}, 0
    external_to_record, outputs_by_group = {}, {}
    start = time.perf_counter()
    try:
        while next_index < len(rows) or live:
            elapsed = time.perf_counter() - start
            common.require(elapsed <= timeout_s, "Service timed out; preserve all outstanding requests")
            while next_index < len(rows):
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
                    "group": row["group"], "external_id": request_id,
                    "scheduled_arrival_s": scheduled,
                    "client_live_at_enqueue": sorted(live),
                }
                service["requests"].append(record)
                # Rendering and native input processing are inside the service clock.
                prompt = {"prompt_token_ids": common.render(tokenizer, row)}
                record["rendered_input_ids"] = prompt["prompt_token_ids"]
                params = sampling_class(temperature=0, max_tokens=row["sampling"]["max_tokens"])
                internal_id = engine.add_request(request_id, prompt, params)
                record.update(internal_id=internal_id, enqueue_s=time.perf_counter() - start)
                record["ingress_delay_s"] = record["enqueue_s"] - scheduled
                live[request_id] = row["group"]
                external_to_record[request_id] = record
                next_index += 1
            if not live:
                if next_index < len(rows):
                    time.sleep(max(0, min(arrivals[next_index] - (time.perf_counter() - start), 0.05)))
                continue
            if arrivals is not None and next_index < len(rows):
                delay = max(0, min(arrivals[next_index] - (time.perf_counter() - start), 0.05))
                if not wait_for_output(engine, delay):
                    continue
            for output in engine.step():
                rid = output.request_id
                common.require(rid in live, "Unknown or repeated output ownership")
                record = external_to_record[rid]
                now = time.perf_counter() - start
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
        service["retirement"] = common.retire(llm)
        service["counter_deltas_by_TP"] = common.counter_delta(before, service["retirement"]["both_TP_drain"])
        common.require(len(outputs_by_group) == len(rows), "The complete request set must finish")
        service["completed"] = True
        return service
    finally:
        service["complete_hot_wall_s"] = time.perf_counter() - start
        service["submitted"] = next_index
        service["client_outstanding_ids"] = sorted(live)
        service["not_submitted_groups"] = [r["group"] for r in rows[next_index:]]


def summarize(service):
    completed = [r for r in service["requests"] if "output" in r]
    tokens = sum(len(r["output"]["outputs"][0]["output_token_ids"]) for r in completed)
    by_id = {r["external_id"]: r for r in completed}
    overlap = []
    for new in completed:
        for old_id in new["client_live_at_enqueue"]:
            old = by_id.get(old_id)
            if old and new.get("first_chunk_s", float("inf")) < old["finished_s"]:
                overlap.append({"new": new["group"], "old": old["group"]})
    return {
        "label": service["label"], "completed": service["completed"],
        "request_count": len(completed), "output_tokens": tokens,
        "complete_hot_wall_s": service["complete_hot_wall_s"],
        "token_per_s": tokens / service["complete_hot_wall_s"],
        "overlap_pairs_from_ordered_client_chunks": overlap,
        "max_ingress_delay_s": max((r["ingress_delay_s"] for r in completed), default=None),
    }


def execute(args):
    from vllm import LLM, SamplingParams

    common.require(args.model and args.draft and args.requests and args.output, "Explicit model, draft, data, output required")
    rows = load_requests(args.requests)
    common.require(1 <= args.concurrency <= args.max_num_seqs, "Invalid closed-loop concurrency")
    common.require(1 <= args.warmup_requests <= len(rows), "Nonempty warmup required")
    common.require(args.repeats >= 1, "Positive repeat count required")
    arrivals = arrival_times(args.arrivals, rows) if args.arrivals else None
    out = Path(args.output)
    common.require(not out.exists(), "Fresh output directory required")
    out.mkdir(parents=True)
    raw = {"schema": "continuous-tree-raw-v2", "quality_qualified": False, "args": vars(args),
           "services": [], "warmup_services": []}
    # OFF uses the requested native default; it is not silently changed to48.
    config = {"budget": args.native_budget, "candidate_size": 64, "amtb": args.amtb, "amtb_profile": args.amtb_profile}
    if args.fixed_budget is not None:
        config["amtb_fixed_budget"] = args.fixed_budget
    cold = time.perf_counter()
    llm = LLM(
        model=args.model, dtype="bfloat16", tensor_parallel_size=2,
        max_num_seqs=args.max_num_seqs, max_model_len=args.context,
        max_num_batched_tokens=args.context, gpu_memory_utilization=0.85,
        seed=42, compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False, enable_prefix_caching=False,
        async_scheduling=False, enforce_eager=True, per_request_spec_decode_metrics="detailed",
        speculative_config={"method": "dflash", "model": args.draft, "num_speculative_tokens": 15, "enforce_eager": True},
        additional_config={"tree_spec_config": config},
    )
    raw["cold_load_and_ready_s"] = time.perf_counter() - cold
    try:
        loaded = llm.collective_rpc(common.RPC, timeout=30, kwargs={"synchronize": False})
        raw["loaded_worker_identity"] = loaded
        raw["loaded_source_identity"] = common.source_identity(loaded)
        tokenizer = llm.get_tokenizer()
        warm = run_service(llm, tokenizer, SamplingParams, rows[:args.warmup_requests], label="warm",
                           concurrency=args.concurrency, service_sink=raw["warmup_services"])
        raw["warmup"] = warm
        common.write_json(out / "raw_results.json", raw)
        for repeat in range(args.repeats):
            service = run_service(llm, tokenizer, SamplingParams, rows, label=f"measure_{repeat}",
                                  concurrency=args.concurrency, arrivals=arrivals, timeout_s=args.timeout,
                                  service_sink=raw["services"])
            # Offline correctness is not part of per-request production execution.
            oracle, by_group = common.oracle_module(), {r["group"]: r for r in rows}
            for record in service["requests"]:
                record["oracle"] = oracle.grade(by_group[record["group"]]["text"], record["output"]["outputs"][0]["text"])
            common.write_json(out / "raw_results.json", raw)
        raw["summaries"] = [summarize(s) for s in raw["services"]]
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
    parser.add_argument("--output")
    parser.add_argument("--amtb", choices=("OFF", "ON"), default="OFF")
    parser.add_argument("--amtb-profile", default="finite8_15_32_v1", help="Must match an actually implemented controller")
    parser.add_argument("--native-budget", type=int, choices=(15, 24, 32, 48), default=48)
    parser.add_argument("--fixed-budget", type=int, choices=(15, 32, 48), help="Internal continuous-controller ablation")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--arrivals", help="Open-loop list of {group, at_s}; otherwise closed-loop immediate replacement")
    parser.add_argument("--warmup-requests", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)
    if not args.run:
        print(json.dumps({"model_loaded": False, "plan": vars(args)}))
        return
    execute(args)


if __name__ == "__main__":
    main()
