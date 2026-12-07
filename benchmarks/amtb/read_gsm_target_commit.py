#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Join the first complete-output difference to two actual Target commits."""

import argparse
import importlib.util
import json
from pathlib import Path


def trace_helpers():
    source = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2/spec_decode/tree/diagnostic_trace.py"
    spec = importlib.util.spec_from_file_location("isolated_causal_trace_reader", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text())


def joined_producer(root, request, offset, rank, helpers):
    events = [json.loads(line) for line in (root / f"target_commit.rank{rank}.jsonl").read_text().splitlines()]
    if [event["event_seq"] for event in events] != list(range(1, len(events) + 1)):
        raise ValueError("Trace events are missing, reordered, or duplicated")
    mapping = request["internal_external_request_ids"]
    if len(mapping) != 1:
        raise ValueError("The minimal reader requires the actual BS1 ownership map")
    request_id = next(iter(mapping))
    matched = helpers.find_committed_token(events, request_id, offset)
    row, sample, token = matched["row"], matched["sample"], matched["token"]
    if token["token_id"] != request["output_token_ids"][offset]:
        raise ValueError("The linked native token does not equal the client-visible token")
    source = token["target_logit_row"]
    top = sample["target_top4"]
    inputs = [
        event
        for event in events
        if event["event"] == "target_inputs"
        and event["target_id"] == sample["target_id"]
        and event["event_seq"] < sample["event_seq"]
    ]
    if len(inputs) != 1:
        raise ValueError("The native sample has no unique earlier actual Target-input record")
    path = helpers.target_semantic_path(inputs[0], row, token)
    prefix = request["prompt_token_ids"] + request["output_token_ids"][:offset]
    if any(not 0 <= item["position"] < len(prefix) or prefix[item["position"]] != item["token_id"] for item in path):
        raise ValueError("The actual source ancestry does not equal the corresponding client-visible greedy prefix")
    return {
        "rank": rank,
        "request_id": request_id,
        "target_id": sample["target_id"],
        "sample_event_seq": sample["event_seq"],
        "commit_event_seq": matched["commit"]["event_seq"],
        "slot": row["slot"],
        "slot_generation": row["slot_generation"],
        "computed_prefix_before": row["computed_prefix_before"],
        "output_offset_before": row["output_offset_before"],
        "scheduled_nonroot_nodes": row["scheduled_nonroot_nodes"],
        "publication": row["publication"],
        "token": token,
        "target_top4_ids": top["ids"][source],
        "target_top4_values": top["values"][source],
        "top1_minus_top2": top["values"][source][0] - top["values"][source][1],
        "actual_target_input_tokens": inputs[0]["num_tokens"],
        "actual_target_input_tokens_after_padding": inputs[0]["num_tokens_after_padding"],
        "actual_source_ancestry": path,
        "source_ancestry_matches_visible_prefix": True,
        "physical_prefix_state_compared": False,
        "commit": matched["commit"],
    }


def compare(left, right):
    helpers = trace_helpers()
    reports = [read_json(root / "diagnostic.json") for root in (left, right)]
    if not all(report["same_engine_trace_output_equal"] for report in reports):
        raise ValueError("Instrumentation changed a complete output; causal cross-mode reading is not qualified")
    rows = [report["results"]["TRACED"] for report in reports]
    if [row["source_index"] for row in rows[0]] != [row["source_index"] for row in rows[1]]:
        raise ValueError("The fixed official question population or order changed")
    comparisons = []
    for first, second in zip(*rows):
        if first["prompt_token_ids"] != second["prompt_token_ids"]:
            raise ValueError("Target input prompt IDs differ")
        a, b = first["output_token_ids"], second["output_token_ids"]
        split = next((index for index, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), None)
        if split is None and len(a) != len(b):
            split = min(len(a), len(b))
        complete_equal = all(
            first[key] == second[key] for key in ("output_token_ids", "text", "finish_reason", "stop_reason")
        )
        record = {
            "source_index": first["source_index"],
            "complete_output_equal": complete_equal,
            "first_token_difference_zero_based": split,
            "output_lengths": [len(a), len(b)],
            "finish_reasons": [first["finish_reason"], second["finish_reason"]],
        }
        if split is not None and split < min(len(a), len(b)):
            record["actual_target_producers"] = [
                [joined_producer(root, request, split, rank, helpers) for rank in (0, 1)]
                for root, request in ((left, first), (right, second))
            ]
        comparisons.append(record)
    return {
        "schema": "gsm8k-ordered-first-difference-causal-reader-v1",
        "budgets": [report["budget"] for report in reports],
        "input_population": reports[0]["indices"],
        "comparisons": comparisons,
        "ordered_target_to_commit_join": True,
        "physical_state_replay_qualified": False,
        "cause": "NOT_YET_IDENTIFIED; different committed text chunk boundaries do not establish the same physical S0",
        "gain": None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.read:
        print(json.dumps({"status": "DRY_RUN_NOT_READ", "input_reads": 0, "model_calls": 0}))
        return 0
    if not all((args.left, args.right, args.output)):
        parser.error("--read requires two completed diagnostic directories and a fresh output file")
    if args.output.exists():
        raise ValueError("Use a fresh reader output")
    result = compare(args.left, args.right)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"ordered_join_completed": True, "output": str(args.output), "model_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
