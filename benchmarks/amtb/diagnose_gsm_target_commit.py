#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slow native BS1 GSM8K causal trace, not a throughput benchmark.

The default performs no I/O or model calls. Root must assign a TP2 pair before
using --run. Train6145 is the known BS1 failure; train1710 is the negative
control. Native fixed budgets are intentional: a controller is unnecessary
for the historical cross-budget failure. This does not claim public ON/BS1
support or make cross-prefix snapshots equivalent physical starting states.
"""

import argparse
import hashlib
import json
from pathlib import Path

from run_columnmap import retire


def load_questions(path, indices):
    from gsm8k_adapter import TRAIN_SHA

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("The complete official train file differs from the pinned source")
    population = [json.loads(line) for line in raw.splitlines()]
    if len(indices) != len(set(indices)) or any(
        type(index) is not int or not 0 <= index < len(population) for index in indices
    ):
        raise ValueError("Distinct in-range official indices required")
    return [dict(source_index=index, **population[index]) for index in indices]


def question_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def run(args):
    from gsm8k_adapter import score
    from vllm import LLM, SamplingParams

    from vllm_ascend.worker.v2.spec_decode.tree.diagnostic_trace import (
        configure_causal_common_builder,
        install_target_commit_trace,
        replay_captured_projection,
    )

    out = Path(args.output)
    if out.exists():
        raise ValueError("Use a fresh diagnostic output directory")
    rows = load_questions(args.train_jsonl, args.indices)
    out.mkdir(parents=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_num_seqs=1,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.85,
        seed=42,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "method": "dflash",
            "model": args.draft,
            "num_speculative_tokens": 15,
            "enforce_eager": True,
        },
        additional_config={"tree_spec_config": {"budget": args.budget, "candidate_size": 64, "amtb": "OFF"}},
    )
    results = {"UNTRACED": [], "TRACED": []}
    try:
        common = llm.collective_rpc(configure_causal_common_builder, timeout=60)
        tokenizer = llm.get_tokenizer()
        installed = None
        for phase in ("UNTRACED", "TRACED"):
            if phase == "TRACED":
                installed = llm.collective_rpc(
                    install_target_commit_trace,
                    timeout=60,
                    kwargs={
                        "output_dir": str(out),
                        "max_output_offset": args.trace_through,
                        "snapshot_target_ids": args.snapshot_target_ids,
                        "snapshot_byte_limit": args.snapshot_byte_limit_mib << 20,
                        "layer0_target2": args.trace_layer0_target2,
                        "layer0_byte_limit": args.layer0_byte_limit_mib << 20,
                        "projection_operands": args.capture_out_proj_operands,
                    },
                )
            for row in rows:
                prompt = question_prompt(tokenizer, row["question"])
                if len(prompt) + args.max_tokens + args.budget + 1 > 2048:
                    raise ValueError(
                        "The fixed context/output contract does not admit this complete diagnostic population"
                    )
                core = llm.llm_engine.engine_core
                core.call_utility("pause_scheduler", "keep", False, False)
                try:
                    internal = list(
                        llm.enqueue(
                            [{"prompt_token_ids": prompt}],
                            SamplingParams(temperature=0, max_tokens=args.max_tokens),
                            use_tqdm=False,
                        )
                    )
                    states = llm.llm_engine.output_processor.request_states
                    mapping = {key: states[key].external_req_id for key in internal}
                finally:
                    core.call_utility("resume_scheduler")
                outputs = llm.wait_for_completion(use_tqdm=False)
                if len(outputs) != 1:
                    raise RuntimeError("Expected the complete native BS1 request")
                result = outputs[0]
                generated = result.outputs[0]
                results[phase].append(
                    {
                        "source_index": row["source_index"],
                        "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                        "prompt_token_ids": prompt,
                        "internal_external_request_ids": mapping,
                        "returned_request_id": result.request_id,
                        "output_token_ids": list(generated.token_ids),
                        "text": generated.text,
                        "finish_reason": generated.finish_reason,
                        "stop_reason": generated.stop_reason,
                        "math_score": score(generated.text, row["answer"]),
                    }
                )
                results[phase][-1]["native_retirement_and_both_tp_drain"] = retire(llm)
                (out / "raw_outputs.json").write_text(json.dumps(results, indent=2) + "\n")
        replay = None
        if args.replay_out_proj_operands:
            # Every complete traced request has already passed native retirement and
            # the both-TP drain above. This extra operator work is never timed as service.
            replay = llm.collective_rpc(replay_captured_projection, timeout=180)
        compared_fields = ("prompt_token_ids", "output_token_ids", "text", "finish_reason", "stop_reason")
        trace_did_not_change_outputs = all(
            all(left[field] == right[field] for field in compared_fields)
            for left, right in zip(results["UNTRACED"], results["TRACED"])
        )
        report = {
            "schema": "gsm8k-native-bs1-ordered-target-commit-diagnostic-v1",
            "budget": args.budget,
            "indices": args.indices,
            "trace_installed": installed,
            "common_builder": common,
            "same_engine_trace_output_equal": trace_did_not_change_outputs,
            "performance_run": False,
            "cross_mode_output_qualified": False,
            "physical_state_replay_qualified": False,
            "layer0_target2_requested": args.trace_layer0_target2,
            "projection_operands_requested": args.capture_out_proj_operands,
            "post_retirement_exact_projection_replay": replay,
            "results": results,
        }
        (out / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
        return {
            "diagnostic_complete": True,
            "output": str(out),
            "requests": len(rows),
            "returns": sum(map(len, results.values())),
            "performance_run": False,
        }
    finally:
        llm.llm_engine.engine_core.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--train-jsonl")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--output")
    parser.add_argument("--budget", type=int, choices=(15, 24, 32, 48), default=48)
    parser.add_argument("--indices", type=int, nargs="+", default=[6145, 1710])
    parser.add_argument("--max-tokens", type=int, choices=(512, 1024, 1536), default=1536)
    parser.add_argument("--trace-through", type=int, default=96)
    parser.add_argument("--snapshot-target-ids", type=int, nargs="*", default=[])
    parser.add_argument("--snapshot-byte-limit-mib", type=int, choices=range(1, 513), default=256)
    parser.add_argument("--trace-layer0-target2", action="store_true")
    parser.add_argument("--layer0-byte-limit-mib", type=int, choices=range(1, 33), default=16)
    parser.add_argument("--capture-out-proj-operands", action="store_true")
    parser.add_argument("--replay-out-proj-operands", action="store_true")
    args = parser.parse_args(argv)
    if args.trace_layer0_target2 and (
        args.indices != [6145]
        or args.budget not in (32, 48)
        or args.max_tokens != 1536
        or args.snapshot_target_ids != [2]
    ):
        parser.error("Layer0 observation requires only 6145, native32/48, cap1536 and --snapshot-target-ids 2")
    if args.capture_out_proj_operands and not args.trace_layer0_target2:
        parser.error("--capture-out-proj-operands requires the complete --trace-layer0-target2 diagnostic")
    if args.replay_out_proj_operands and not args.capture_out_proj_operands:
        parser.error("--replay-out-proj-operands requires --capture-out-proj-operands")
    if args.run:
        if not all((args.train_jsonl, args.model, args.draft, args.output)):
            parser.error("--run requires model, draft, official train-jsonl and fresh output")
        result = run(args)
    else:
        result = {"status": "DRY_RUN_NOT_EXECUTED", "model_calls": 0, "input_reads": 0}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
