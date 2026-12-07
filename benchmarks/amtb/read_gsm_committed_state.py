#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare bounded real pre-Target read-state snapshots; default does no I/O."""

import argparse
import json
import re
from pathlib import Path


def compare_tensor(left, right):
    import torch

    if left.shape != right.shape or left.dtype != right.dtype:
        return {
            "same_shape_dtype": False,
            "shapes": [list(left.shape), list(right.shape)],
            "dtypes": [str(left.dtype), str(right.dtype)],
            "bitwise_equal": False,
        }
    difference = left != right
    flat = difference.reshape(-1).nonzero()
    return {
        "same_shape_dtype": True,
        "shape": list(left.shape),
        "dtype": str(left.dtype),
        "bitwise_equal": bool(torch.equal(left, right)),
        "different_elements": int(difference.sum()),
        "first_different_flat_index": int(flat[0]) if flat.numel() else None,
        "max_absolute_difference": float((left.float() - right.float()).abs().max()) if left.numel() else 0.0,
    }


def layer_order(name):
    layer = re.search(r"\.layers\.(\d+)\.", name)
    return int(layer[1]) if layer else -1, name


def compare_states(left, right):
    if set(left["layers"]) != set(right["layers"]):
        raise ValueError("The actual Target state layer inventory differs")
    if left["computed_prefix"] != right["computed_prefix"] or left["target_id"] != right["target_id"]:
        raise ValueError("The snapshots do not come from the same committed boundary and Target ID")
    if int(left["input_ids"][0]) != int(right["input_ids"][0]) or int(left["positions"][0]) != int(
        right["positions"][0]
    ):
        raise ValueError("The current root semantic input differs before comparing physical state")
    comparisons, first_difference = [], None
    for name in sorted(left["layers"], key=layer_order):
        a, b = left["layers"][name], right["layers"][name]
        if a["kind"] != b["kind"]:
            raise ValueError("The actual layer changed its state-consumption kind")
        a, b = a["read_state"], b["read_state"]
        if "root_ssm" in a:
            components = ("root_ssm", "committed_conv_history_oldest_first")
            states = {key: compare_tensor(a[key], b[key]) for key in components}
            indices = [
                {key: item[key] for key in ("root_ssm_page", "conv_page", "conv_source_columns", "consumer_route")}
                for item in (a, b)
            ]
        else:
            states = {
                key: compare_tensor(a[key]["computed_prefix_values"], b[key]["computed_prefix_values"])
                for key in ("key", "value")
            }
            indices = [
                {
                    key: {
                        field: item[key][field]
                        for field in ("physical_pages", "kernel_block_size", "computed_prefix_length")
                    }
                    for key in ("key", "value")
                }
                for item in (a, b)
            ]
        equal = all(value["bitwise_equal"] for value in states.values())
        if not equal and first_difference is None:
            first_difference = name
        comparisons.append(
            {"layer": name, "all_captured_reads_bitwise_equal": equal, "components": states, "actual_indices": indices}
        )
    return {
        "computed_prefix": left["computed_prefix"],
        "target_id": left["target_id"],
        "actual_target_tokens": [left["actual_target_tokens"], right["actual_target_tokens"]],
        "copied_tensor_payload_bytes": [left["copied_tensor_payload_bytes"], right["copied_tensor_payload_bytes"]],
        "all_captured_existing_state_reads_bitwise_equal": first_difference is None,
        "first_transformer_layer_with_different_preexisting_read_state": first_difference,
        "layers": comparisons,
        "physical_state_replay_qualified": False,
        "scope": "existing read-state at this Target boundary; not a same-S0 full-engine replay or first-writer proof",
    }


def load_qualified(path):
    import torch

    report = json.loads((path.parent / "diagnostic.json").read_text())
    if not report["same_engine_trace_output_equal"]:
        raise ValueError("The snapshot diagnostic changed a complete output")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not state["diagnostic_device_drain_before_and_after"] or state["physical_state_replay_qualified"]:
        raise ValueError("The snapshot has an unexpected drain or replay claim")
    trace = path.with_name(path.name.split(".target")[0] + ".jsonl")
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    matches = [
        event for event in events if event["event"] == "physical_snapshot" and event["target_id"] == state["target_id"]
    ]
    if len(matches) != 1 or Path(matches[0]["path"]) != path:
        raise ValueError("The snapshot has no unique actual Target trace binding")
    owners = [
        row
        for row in report["results"]["TRACED"]
        if set(row["internal_external_request_ids"]) == set(state["request_ids"])
    ]
    if len(owners) != 1:
        raise ValueError("The physical snapshot has no unique complete client-output owner")
    return state, {
        "source_index": owners[0]["source_index"],
        "prompt_token_ids": owners[0]["prompt_token_ids"],
        "instrumentation_full_output_equal": True,
        "budget": report["budget"],
        "path": str(path),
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
        parser.error("--read requires two completed snapshot files and a fresh output")
    if args.output.exists():
        raise ValueError("Use a fresh state-reader output")
    left, left_identity = load_qualified(args.left)
    right, right_identity = load_qualified(args.right)
    if (
        left_identity["source_index"] != right_identity["source_index"]
        or left_identity["prompt_token_ids"] != right_identity["prompt_token_ids"]
    ):
        raise ValueError("Different official input/prompt identities cannot qualify a state comparison")
    result = compare_states(left, right)
    for identity in (left_identity, right_identity):
        identity.pop("prompt_token_ids")
    result["identities"] = [left_identity, right_identity]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_captured_existing_state_reads_bitwise_equal": result[
                    "all_captured_existing_state_reads_bitwise_equal"
                ],
                "first_different_layer": result["first_transformer_layer_with_different_preexisting_read_state"],
                "model_calls": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
