#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""N15/C48 native fixed-action versus real continuous ON; diagnostic only.

Default is zero input reads and zero model calls. Root alone assigns devices.
Each arm runs one official request, retires it, then repeats with the ordered
Target-to-commit observer through output offset96. Full outputs are retained.
Never use these timings as performance data.
"""

import argparse
import hashlib
import json
from pathlib import Path


def configuration(mode, model, draft):
    tree = {"budget": 48, "candidate_size": 64, "amtb_profile": "continuous_v2", "amtb": "OFF"}
    if mode == "on":
        tree.update(amtb="ON", amtb_fixed_budget=15)
    elif mode != "native":
        raise ValueError("Unknown fixed-action diagnostic arm")
    return dict(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_num_seqs=8,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        num_gpu_blocks_override=2176,
        gpu_memory_utilization=0.85,
        seed=42,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        per_request_spec_decode_metrics="detailed",
        speculative_config={"method": "dflash", "model": draft, "num_speculative_tokens": 15, "enforce_eager": True},
        additional_config={"tree_spec_config": tree},
    )


def question(path, index):
    from gsm8k_adapter import TRAIN_SHA

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("The official complete train file differs from its pinned source")
    return json.loads(raw.splitlines()[index])


def run(args):
    from diagnostic_same_budget import finish_same_budget_audit, install_same_budget_audit, set_same_budget_phase
    from gsm8k_adapter import score
    from run_columnmap import retire
    from vllm import LLM, SamplingParams

    from vllm_ascend.worker.v2.spec_decode.tree.diagnostic_trace import install_target_commit_trace

    out = Path(args.output)
    if out.exists():
        raise ValueError("Use a fresh diagnostic output directory")
    row = question(args.train_jsonl, args.index)
    out.mkdir(parents=True)
    config = configuration(args.mode, args.model, args.draft)
    llm = LLM(**config)
    results, installed = {}, None
    try:
        audit = llm.collective_rpc(
            install_same_budget_audit, timeout=60, kwargs={"mode": args.mode, "output_dir": str(out)}
        )
        tokenizer = llm.get_tokenizer()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["question"]}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(prompt) + 1536 + 48 + 1 > 2048:
            raise ValueError("The full output/context contract does not fit")
        for phase in ("UNTRACED", "TRACED"):
            if phase == "TRACED":
                installed = llm.collective_rpc(
                    install_target_commit_trace,
                    timeout=60,
                    kwargs={
                        "output_dir": str(out),
                        "max_output_offset": 96,
                        "snapshot_target_ids": [2],
                        "snapshot_byte_limit": 128 << 20,
                        "layer0_target2": False,
                        "projection_operands": False,
                    },
                )
            llm.collective_rpc(set_same_budget_phase, timeout=60, kwargs={"phase": phase})
            core = llm.llm_engine.engine_core
            core.call_utility("pause_scheduler", "keep", False, False)
            try:
                internal = list(
                    llm.enqueue(
                        [{"prompt_token_ids": prompt}],
                        SamplingParams(temperature=0, max_tokens=1536),
                        use_tqdm=False,
                    )
                )
                states = llm.llm_engine.output_processor.request_states
                mapping = {key: states[key].external_req_id for key in internal}
            finally:
                core.call_utility("resume_scheduler")
            outputs = llm.wait_for_completion(use_tqdm=False)
            if len(outputs) != 1:
                raise RuntimeError("The complete BS1 request did not return exactly once")
            result, generated = outputs[0], outputs[0].outputs[0]
            results[phase] = dict(
                source_index=args.index,
                question_sha256=hashlib.sha256(row["question"].encode()).hexdigest(),
                prompt_token_ids=prompt,
                internal_external_request_ids=mapping,
                returned_request_id=result.request_id,
                output_token_ids=list(generated.token_ids),
                output_token_count=len(generated.token_ids),
                text=generated.text,
                finish_reason=generated.finish_reason,
                stop_reason=generated.stop_reason,
                math_score=score(generated.text, row["answer"]),
                native_retirement_and_both_tp_drain=retire(llm),
            )
            (out / "raw_outputs.json").write_text(json.dumps(results, indent=2) + "\n")
        final = llm.collective_rpc(finish_same_budget_audit, timeout=60)
        fields = ("prompt_token_ids", "output_token_ids", "text", "finish_reason", "stop_reason")
        equal = all(results["UNTRACED"][field] == results["TRACED"][field] for field in fields)
        report = dict(
            schema="gsm-same-N15-C48-diagnostic-v1",
            mode=args.mode,
            source_index=args.index,
            diagnostic_only=True,
            performance_run=False,
            physical_C=48,
            logical_N=15,
            external_requests_per_phase=1,
            configured_max_num_seqs=8,
            shared_num_blocks=2176,
            layer0_M33_M49_observer_enabled=False,
            configuration=config,
            audit_installed=audit,
            trace_installed=installed,
            audit_final=final,
            same_engine_ordered_trace_output_equal=equal,
            cross_mode_output_qualified=False,
            physical_state_replay_qualified=False,
            results=results,
        )
        (out / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
        if not equal:
            raise RuntimeError("The ordered observer changed this same-engine output; inspect raw outputs")
        return dict(
            diagnostic_complete=True,
            diagnostic_only=True,
            performance_run=False,
            mode=args.mode,
            output=str(out),
            output_token_counts={key: value["output_token_count"] for key, value in results.items()},
        )
    finally:
        llm.llm_engine.engine_core.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--mode", choices=("native", "on"), default="native")
    parser.add_argument("--train-jsonl")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--output")
    parser.add_argument("--index", type=int, choices=(6145, 1710), default=6145)
    args = parser.parse_args(argv)
    if args.run:
        if not all((args.train_jsonl, args.model, args.draft, args.output)):
            parser.error("--run requires official train-jsonl, model, draft and fresh output")
        result = run(args)
    else:
        result = dict(
            status="DRY_RUN_NOT_EXECUTED",
            diagnostic_only=True,
            model_calls=0,
            input_reads=0,
            mode=args.mode,
            physical_C=48,
            logical_N=15,
            max_num_seqs=8,
            num_gpu_blocks_override=2176,
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
