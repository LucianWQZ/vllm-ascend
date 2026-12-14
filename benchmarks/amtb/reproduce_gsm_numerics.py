#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce finite complete-greedy equivalence through normal configuration.

Supply the model, draft model, official GSM train JSONL, and a fresh output
directory. No answer, private tensor capture, reference output, worker numerical
installer, or callable RPC is used. This correctness reference pays the selected
projection, norm and attention costs; it is not a speed benchmark.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

MODE = "qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4"
CANDIDATE_MODE = "qwen3_5_fixed64_ba16_norm16_qs1_ref_v5"
BATCHED_MODE = "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6"
M16_BATCHED_MODE = "qwen3_5_fixed16_norm16_q1b16kv128_v7"
FIELDS = ("input_token_ids", "output_token_ids", "text", "finished", "finish_reason", "stop_reason")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_complete(left, right):
    return {field: left[field] == right[field] for field in FIELDS}


def configuration(args, role, directory):
    options = dict(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_num_seqs=8,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.85,
        seed=42,
        enforce_eager=True,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        compilation_config=dict(mode=0, cudagraph_mode="NONE"),
        additional_config=dict(
            target_numerics=getattr(args, "target_numerics", MODE),
            target_linear_execution=getattr(args, "target_linear_execution", "fixed_row_tile"),
            runtime_config_path=str(directory / "runtime_config.json"),
            runtime_report_dir=str(directory / "runtime_report"),
            runtime_config_hot_reload=False,
        ),
    )
    if role != "AR":
        options.update(
            speculative_config=dict(method="dflash", model=args.draft, num_speculative_tokens=15, enforce_eager=True)
        )
        if args.pool is not None:
            options["num_gpu_blocks_override"] = args.pool
        options["additional_config"]["tree_spec_config"] = dict(
            budget=int(role[4:]),
            candidate_size=64,
            amtb="OFF",
            amtb_workload_scope=f"gsm8k-natural-v1/question-only/cap{args.max_tokens}",
            amtb_profile="continuous_v2" if args.selector == "common_top64" else None,
        )
    return options


def check_binding(rows, role, mode=MODE, linear_execution="fixed_row_tile"):
    assert mode in (MODE, CANDIDATE_MODE, BATCHED_MODE, M16_BATCHED_MODE)
    assert linear_execution in ("fixed_row_tile", "bmm16_two_families_v1")
    assert linear_execution == "fixed_row_tile" or mode == M16_BATCHED_MODE
    assert len(rows) == 2 and {row["rank"] for row in rows} == {0, 1}
    for row in rows:
        assert row["numerical_version"] == mode and row["status_installs_numerics"] is False
        assert row["linear_execution"] == linear_execution
        assert row["decoder_execution_counts"] == (
            {"fixed_row_tile": 192, "bmm16_two_families_v1": 112}
            if linear_execution == "bmm16_two_families_v1"
            else {"fixed_row_tile": 304}
        )
        assert row["head_execution_counts"] == {"fixed_row_tile": 1}
        if mode in (BATCHED_MODE, M16_BATCHED_MODE):
            assert row["common_attention_workspace_reserve_bytes"] == 128 * 1024 * 1024
        assert row["matrix_count"] == row["matrix_keep_nd_count"] == 305
        assert row["decoder_row_tile_counts"] == (
            {"64": 256, "16": 48} if mode in (CANDIDATE_MODE, BATCHED_MODE) else {"16": 304}
        )
        assert row["head_row_tile_counts"] == ({"64": 1} if mode in (CANDIDATE_MODE, BATCHED_MODE) else {"16": 1})
        assert row["matrix_method_counts"] == {"FixedRowTargetLinearMethod": 304, "FixedRowTargetHeadMethod": 1}
        assert row["matrix_format_counts"] in ({"2": 305}, {"ND": 305})
        assert row["matrix_dtype_counts"] == {"torch.bfloat16": 305}
        assert row["norm_site_count"] == row["marked_norm_site_count"] == 129
        assert "residual=None stays native" in row["norm_contract"]
        assert row["full_attention_count"] == row["marked_full_attention_count"] == 16
        assert row["actual_head_method"] == "FixedRowTargetHeadMethod"
        assert row["speculator_is_none"] == (role == "AR")
        assert row["actual_shared_head_alias"] == (role != "AR")
        assert not row["draft_fixed_nonhead"] and row["request_slots_before_generation"] == 0
        assert row["actual_budget"] == row["physical_capacity"] == (None if role == "AR" else int(role[4:]))


def load_retire(ascend):
    source = Path(ascend.__file__).resolve().parents[1] / "benchmarks/amtb/run_columnmap.py"
    spec = importlib.util.spec_from_file_location("gsm_numerics_retire", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.retire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Absent means print a plan without importing the runtime")
    for name in ("model", "draft", "gsm-jsonl", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--indices", nargs="+", type=int, default=[1710, 6145])
    parser.add_argument(
        "--target-numerics", choices=(MODE, CANDIDATE_MODE, BATCHED_MODE, M16_BATCHED_MODE), default=MODE
    )
    parser.add_argument(
        "--target-linear-execution", choices=("fixed_row_tile", "bmm16_two_families_v1"), default="fixed_row_tile"
    )
    parser.add_argument(
        "--selector",
        choices=("common_top64", "native"),
        default="common_top64",
        help="Default is the controlled common-Top64 numerical regression, not native performance",
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=None,
        help="Optional explicit block pool; default uses each role's native safe planner",
    )
    parser.add_argument("--max-tokens", type=int, choices=(512, 1024, 1536), default=1536)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(model_loaded=False, numerical_version=args.target_numerics, plan=vars(args))))
        return
    from vllm import LLM, SamplingParams

    import vllm_ascend

    output = Path(args.output)
    assert not output.exists(), "Use a fresh output directory"
    assert args.pool is None or args.pool > 0
    assert args.max_tokens > 0 and len(args.indices) == len(set(args.indices))
    lines = Path(args.gsm_jsonl).read_bytes().splitlines()
    assert all(0 <= index < len(lines) for index in args.indices), "Requested GSM JSONL row is absent"
    questions = {index: json.loads(lines[index])["question"] for index in args.indices}
    assert all(isinstance(question, str) and question for question in questions.values())
    output.mkdir(parents=True)
    report = dict(
        schema="gsm-common-numerics-complete-reproduction-v1",
        numerical_version=args.target_numerics,
        linear_execution=args.target_linear_execution,
        functional_only=True,
        performance_claim=False,
        driver_sha256=digest(__file__),
        input_sha256=digest(args.gsm_jsonl),
        indices=args.indices,
        selector=args.selector,
        resource_contract=(
            "TP2/eager/0.85 memory; tree C=N; own native safe pools unless explicit --pool; AR own planner"
        ),
        numeric_scope=(
            "305 matrices including shared drafter head;129 marked norms,"
            "128 residual SDK16 paths;16 Target full-attention QS1 instances"
        ),
        arms={},
        execution_complete=False,
    )
    retire = load_retire(vllm_ascend)

    def save():
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    started = time.perf_counter()
    try:
        for role in ("TREE32", "TREE48", "AR"):
            directory = output / role.lower()
            directory.mkdir()
            config = configuration(args, role, directory)
            arm = dict(configuration=config, results={})
            report["arms"][role] = arm
            save()
            cold = time.perf_counter()
            llm = LLM(**config)
            arm["load_and_ready_wall_s"] = time.perf_counter() - cold
            try:
                observation_started = time.perf_counter()
                arm["actual_bindings"] = llm.collective_rpc("common_numerics_status", timeout=90)
                save()
                check_binding(arm["actual_bindings"], role, args.target_numerics, args.target_linear_execution)
                rpc = "target_only_status" if role == "AR" else "tree_speculation_status"
                runtime_options = dict(synchronize=False)
                if role != "AR":
                    runtime_options["deployment_identity"] = True
                arm["startup_runtime"] = llm.collective_rpc(rpc, timeout=90, kwargs=runtime_options)
                arm["startup_observation_wall_s"] = time.perf_counter() - observation_started
                save()
                eos = set()
                for value in (
                    llm.renderer.get_eos_token_id(),
                    llm.input_processor.generation_config_fields.get("eos_token_id"),
                ):
                    eos.update([] if value is None else [value] if isinstance(value, int) else value)
                assert eos
                arm["eos_ids"] = sorted(eos)
                for index, question in questions.items():
                    prompt = llm.get_tokenizer().apply_chat_template(
                        [dict(role="user", content=question)],
                        tokenize=True,
                        return_dict=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    hot = time.perf_counter()
                    generated = llm.generate(
                        [dict(prompt_token_ids=prompt)],
                        SamplingParams(temperature=0, max_tokens=args.max_tokens),
                        use_tqdm=False,
                    )
                    assert len(generated) == 1 and len(generated[0].outputs) == 1
                    request, answer = generated[0], generated[0].outputs[0]
                    result = dict(
                        input_token_ids=list(request.prompt_token_ids),
                        output_token_ids=list(answer.token_ids),
                        text=answer.text,
                        finished=request.finished,
                        finish_reason=answer.finish_reason,
                        stop_reason=answer.stop_reason,
                        generation_wall_s=time.perf_counter() - hot,
                    )
                    arm["results"][str(index)] = result
                    save()
                    assert result["input_token_ids"] == prompt
                    assert result["finished"] and result["finish_reason"] == "stop"
                    assert result["stop_reason"] is None or result["stop_reason"] in eos
                    assert result["output_token_ids"] and result["output_token_ids"][-1] in eos
                    assert not any(token in eos for token in result["output_token_ids"][:-1])
                    result["retirement"] = retire(llm, rpc=rpc)
                    save()
            finally:
                llm.llm_engine.engine_core.shutdown()
                arm["shutdown_returned"] = True
                save()
        report["comparisons"] = {
            role: {
                index: compare_complete(result, report["arms"]["AR"]["results"][index])
                for index, result in arm["results"].items()
            }
            for role, arm in report["arms"].items()
        }
        report["complete_output_equal"] = all(
            all(fields.values()) for arm in report["comparisons"].values() for fields in arm.values()
        )
        report["execution_complete"] = True
        assert report["complete_output_equal"], "Complete greedy outputs differ; inspect results.json"
    except BaseException as error:
        report["failure"] = dict(type=type(error).__name__, message=str(error)[:1000])
        raise
    finally:
        report["total_wall_s"] = time.perf_counter() - started
        save()
    print(json.dumps(dict(results=str(output / "results.json"), complete_output_equal=True)))


if __name__ == "__main__":
    main()
