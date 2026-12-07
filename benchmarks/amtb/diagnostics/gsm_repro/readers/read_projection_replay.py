#!/usr/bin/env python3
"""Read completed explicit projection captures/replays on CPU; default performs no I/O."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--left", type=Path, help="Completed native48 diagnostic directory")
    parser.add_argument("--right", type=Path, help="Completed native32 diagnostic directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previous-run", type=Path, help="Optional frozen previous pre-TP pair for full-output continuity")
    args = parser.parse_args()
    if not args.read:
        print(json.dumps({"status": "DRY_RUN_NOT_READ", "input_reads": 0, "model_calls": 0}))
        return
    if not all((args.source, args.left, args.right, args.output)) or args.output.exists():
        parser.error("--read requires a frozen source, two completed diagnostics and fresh output")
    sys.path.insert(0, str(args.source / "benchmarks/amtb"))
    from read_gsm_layer0 import common_semantics, compare_observations, load_observation, same_committed_reads
    import torch

    torch.set_num_threads(1)

    def equal(a, b):
        return a.shape == b.shape and a.dtype == b.dtype and bool(
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    def diff(a, b):
        same = a.shape == b.shape and a.dtype == b.dtype
        indices = (a != b).nonzero() if same else []
        return {"same_shape_dtype": same, "bytes_equal": equal(a, b),
                "different_values": len(indices) if same else None,
                "max_absolute_difference": float((a.float() - b.float()).abs().max()) if same else None,
                "first_differences": [{"index": x.tolist(), "left": float(a[tuple(x)]),
                                       "right": float(b[tuple(x)])} for x in indices[:8]]}

    def qualified_outputs(directory, n):
        diagnostic = json.loads((directory / "diagnostic.json").read_text())
        raw = json.loads((directory / "raw_outputs.json").read_text())
        assert diagnostic["budget"] == n and diagnostic["indices"] == [6145]
        assert diagnostic["same_engine_trace_output_equal"] and diagnostic["projection_operands_requested"]
        fields = ("source_index", "question_sha256", "prompt_token_ids", "output_token_ids", "text", "finish_reason", "stop_reason")
        records = [raw[k][0] for k in ("UNTRACED", "TRACED")]
        assert all(records[0][key] == records[1][key] for key in fields)
        for phase, row in zip(("UNTRACED", "TRACED"), records):
            assert all(row[key] == diagnostic["results"][phase][0][key] for key in fields)
            drains = row["native_retirement_and_both_tp_drain"]["both_TP_drain"]
            assert sorted(x["rank"] for x in drains) == [0, 1]
            assert all(not x["failed"] and x["native_idle_after_synchronize"] for x in drains)
        if args.previous_run is not None:
            previous = json.loads((args.previous_run / "runtime" / f"GSM_OUTPROJ_PRETP_NATIVE{n}_6145_T2_A1" / "raw_outputs.json").read_text())
            assert all(records[i][key] == previous[phase][0][key] for i, phase in enumerate(("UNTRACED", "TRACED")) for key in fields)
        return {"native_budget": n, "same_engine_instrumentation_full_output_equal": True,
                "both_TP_native_retirement_and_drain": True, "output_tokens": len(records[0]["output_token_ids"]),
                "finish_reason": records[0]["finish_reason"], "stop_reason": records[0]["stop_reason"],
                "complete_fields_match_previous_same_native_N": True if args.previous_run is not None else None,
                "AMTB_ON_vs_native_same_N_tested": False}

    outputs = [qualified_outputs(path, n) for path, n in ((args.left, 48), (args.right, 32))]
    ranks = []
    for rank in (0, 1):
        captures, replays, observations, states, semantics = [], [], [], [], []
        for directory, n in ((args.left, 48), (args.right, 32)):
            base = f"target_commit.rank{rank}.target2"
            cp, rp = directory / f"{base}.outproj.pt", directory / f"{base}.outproj-replay.pt"
            capture = torch.load(cp, map_location="cpu", weights_only=True)
            replay = torch.load(rp, map_location="cpu", weights_only=True)
            observation, state, identity, inputs = load_observation(directory / f"{base}.layer0.pt")
            trace = [json.loads(line) for line in (directory / f"target_commit.rank{rank}.jsonl").read_text().splitlines()]
            assert [x["event_seq"] for x in trace] == list(range(1, len(trace) + 1))
            for event, path in (("projection_operands_snapshot", cp), ("projection_exact_apply_replay", rp)):
                matches = [x for x in trace if x["event"] == event and x["target_id"] == 2]
                assert len(matches) == 1 and Path(matches[0]["path"]) == path
            assert capture["schema"] == "gsm-target2-outproj-exact-operands-v1"
            assert capture["target_id"] == 2 and capture["computed_prefix"] == 81
            assert capture["native_M"] == n + 1 and capture["target_rows"] == observation["target_rows"]
            assert Path(capture["committed_read_snapshot"]) == Path(observation["committed_read_snapshot"])
            assert Path(capture["layer0_snapshot"]) == directory / f"{base}.layer0.pt"
            assert capture["source_sha256"] == hashlib.sha256(Path(capture["source_file"]).read_bytes()).hexdigest()
            assert capture["actual_route"]["attributes"]["tp_rank"] == rank
            assert capture["actual_route"]["attributes"]["tp_size"] == 2
            assert replay["capture"] == str(cp) and replay["native_M"] == n + 1
            arrays = [capture[k] for k in ("input", "weight", "output")]
            assert sum(x.numel() * x.element_size() for x in arrays) == capture["copied_tensor_payload_bytes"]
            assert capture["copied_tensor_payload_bytes"] <= capture["tensor_payload_byte_limit"] <= 32 << 20
            event = next(x for x in observation["events"] if x["stage"] == "gdn.out_proj")
            assert equal(capture["input"][:33], event["inputs"]["input_"]["values"])
            assert equal(capture["output"][:33], observation["out_proj_pre_tp"]["output_parallel"]["values"])
            actual_reproduced = all(equal(replay["outputs"][name], capture["output"]) for name in ("A1", "A2", "A3"))
            assert actual_reproduced == replay["all_native_M_replays_reproduce_actual_full_output"]
            captures.append(capture); replays.append(replay); observations.append(observation)
            states.append(state); semantics.append(inputs)
        assert common_semantics(*semantics) and same_committed_reads(*states)
        a, b = captures
        same_weight = equal(a["weight"], b["weight"])
        same_input = equal(a["input"][:33], b["input"])
        route_fields = ("apply_callable", "quant_method_class", "actual_route")
        same_route = all(a[k] == b[k] for k in route_fields)
        native_repeat = [all(equal(r["outputs"][name], c["output"]) for name in ("A1", "A2", "A3"))
                         for c, r in zip(captures, replays)]
        small_repeat = equal(replays[0]["outputs"]["B1"], replays[0]["outputs"]["B2"])
        cross = diff(replays[0]["outputs"]["A1"][:33], replays[0]["outputs"]["B1"])
        ranks.append({"tp_rank": rank, "all_current_committed_state_reads_byte_equal": True,
                      "common_semantic_inputs_and_closed_ancestry_equal": True,
                      "full_actual_weight_bytes_equal_across_native_M": same_weight,
                      "actual_common_input_bytes_equal_across_native_M": same_input,
                      "same_actual_registered_apply_route": same_route,
                      "native_M_replays_reproduce_original_full_local_output": native_repeat,
                      "B33_repeats_equal": small_repeat,
                      "A49_common33_vs_B33": cross,
                      "B33_vs_separate_native32_full_local_output": diff(replays[0]["outputs"]["B1"], b["output"]),
                      "actual_native48_common33_vs_native32": diff(a["output"][:33], b["output"]),
                      "controlled_M_sensitivity_confirmed": same_weight and same_input and same_route and all(native_repeat)
                          and small_repeat and not cross["bytes_equal"],
                      "capture_payload_bytes_per_arm": [x["copied_tensor_payload_bytes"] for x in captures],
                      "actual_input_layouts": [x["input_layout"] for x in captures],
                      "actual_weight_layouts": [x["weight_layout"] for x in captures],
                      "layer0_boundary_comparison": compare_observations(*observations)})
        del captures, replays, observations, states, semantics
    report = {"schema": "gsm-projection-exact-replay-pair-reader-v1", "outputs": outputs, "ranks": ranks,
              "physical_state_replay_qualified": False, "unique_low_level_kernel_identified": False,
              "Target9_argmax_root_cause_proven": False, "GSM_qualified_speed_gain": None,
              "scope": "One Target2 layer0 local projection; same-native-M replay and controlled M49/M33 with independent operand copies",
              "model_calls": 0}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "controlled_M_sensitivity_confirmed_per_rank":
                      [x["controlled_M_sensitivity_confirmed"] for x in ranks], "model_calls": 0}))


if __name__ == "__main__":
    main()
