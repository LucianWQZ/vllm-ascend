#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read two completed Target2 layer0 observations; default does no I/O."""

import argparse
import json
import re
from pathlib import Path

from read_gsm_committed_state import load_qualified


def tensor_difference(left, right):
    import torch

    same = left.shape == right.shape and left.dtype == right.dtype
    equal = same and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    return {
        "same_shape_dtype": same,
        "bytes_equal": bool(equal),
        "different_values": int((left != right).sum()) if same else None,
        "max_absolute_difference": float((left.float() - right.float()).abs().max()) if same and left.numel() else None,
    }


def compare_values(left, right, tensor_compare=tensor_difference, path=""):
    tensors, differences = [], []

    def visit(a, b, location):
        if isinstance(a, dict) and "selected_shape" in a and "values" in a:
            if (
                not isinstance(b, dict)
                or any(a[key] != b.get(key) for key in ("selected_shape", "rows_per_query", "dtype"))
                or a.get("query_axis", 0) != b.get("query_axis", 0)
            ):
                differences.append(location)
                return
            result = tensor_compare(a["values"], b["values"])
            tensors.append({"path": location, **result})
            if not result["bytes_equal"]:
                differences.append(location)
        elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for key in a:
                visit(a[key], b[key], f"{location}.{key}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for index, (x, y) in enumerate(zip(a, b)):
                visit(x, y, f"{location}[{index}]")
        elif type(a) is not type(b) or a != b:
            differences.append(location)

    visit(left, right, path)
    return {
        "all_equal": not differences,
        "first_different_path": differences[0] if differences else None,
        "tensors": tensors,
    }


def compare_out_proj_split(left, right, stages, tensor_compare):
    observations = [item.get("out_proj_pre_tp") for item in (left, right)]
    if observations == [None, None]:
        return None
    if any(item is None for item in observations):
        raise ValueError("The actual pre-TP observation is missing in one arm")
    for observation, native in zip(observations, (left, right)):
        if (
            observation["schema"] != "gsm-layer0-out-proj-pre-tp-v1"
            or observation["call_count"] != 1
            or any(
                observation[key] is not True
                for key in (
                    "input_is_current_module_operand",
                    "quant_method_is_current_instance",
                    "bias_is_none",
                    "weight_values_not_copied",
                    "copied_before_return_to_row_parallel_forward",
                    "diagnostic_device_drain_before_clone",
                )
            )
            or observation["input_reference"] != "gdn.out_proj.inputs.input_"
            or observation["input_identity"]["shape"][0] != native["target_actual_tokens"]
            or observation["output_parallel"]["source_shape"][0] != native["target_actual_tokens"]
        ):
            raise ValueError("Unqualified actual pre-TP output boundary")
    a, b = observations
    if any(a[key] != b[key] for key in ("attributes", "quant_method_class", "apply_source")):
        raise ValueError("The actual pre-TP invocation route differs")
    matches = [stage for stage in stages if stage["stage"] == "gdn.out_proj"]
    if len(matches) != 1:
        raise ValueError("Require the unique actual out projection module boundary")
    stage = matches[0]
    local = compare_values(a["output_parallel"], b["output_parallel"], tensor_compare)
    boundary = None
    if not stage["inputs"]["all_equal"]:
        boundary = "upstream_common_input_difference"
    elif not local["all_equal"]:
        boundary = "local_projection_output_before_tp"
    elif not stage["outputs"]["all_equal"]:
        boundary = "tp_path_after_equal_local_projection_output"
    return {
        "common_module_inputs_byte_equal": stage["inputs"]["all_equal"],
        "local_output_before_tp": local,
        "post_tp_module_outputs_byte_equal": stage["outputs"]["all_equal"],
        "first_difference_within_out_proj_path": boundary,
        "weight_values_equal_proven": False,
        "complete_native_operands_equal_proven": False,
        "scope": "actual common33 local output cloned before returning to row-parallel forward and its TP path",
    }


def compare_observations(left, right, tensor_compare=tensor_difference):
    if any(item["target_id"] != 2 or item["common_queries"] != 33 for item in (left, right)):
        raise ValueError("Require the same audited Target2/common33 observation")
    if left["source_sha256"] != right["source_sha256"]:
        raise ValueError("Observation implementations differ")
    stages = [[event["stage"] for event in item["events"]] for item in (left, right)]
    if stages[0] != stages[1] or any(
        [event["call_index"] for event in item["events"]] != list(range(len(item["events"]))) for item in (left, right)
    ):
        raise ValueError("The actual module call sequence differs or is incomplete")
    identity_fields = ("class", "method", "quant_method", "custom_op", "parameters")
    if left["inventory"].keys() != right["inventory"].keys() or any(
        any(left["inventory"][key][field] != right["inventory"][key][field] for field in identity_fields)
        for key in left["inventory"]
    ):
        raise ValueError("The actual module inventory differs")
    entry = compare_values(left["layer0_entry"], right["layer0_entry"], tensor_compare)
    first = None if entry["all_equal"] else {"stage": "layer0_entry", "part": "inputs"}
    first_same_inputs, comparisons = None, []
    for a, b in zip(left["events"], right["events"]):
        inputs = compare_values(a["inputs"], b["inputs"], tensor_compare)
        outputs = compare_values(a["outputs"], b["outputs"], tensor_compare)
        if first is None and (not inputs["all_equal"] or not outputs["all_equal"]):
            first = {"stage": a["stage"], "part": "inputs" if not inputs["all_equal"] else "outputs"}
        if first_same_inputs is None and inputs["all_equal"] and not outputs["all_equal"]:
            first_same_inputs = {
                "stage": a["stage"],
                "is_first_observed_difference": first == {"stage": a["stage"], "part": "outputs"},
            }
        comparisons.append({"stage": a["stage"], "inputs": inputs, "outputs": outputs})
    exit_values = compare_values(left["layer0_exit"], right["layer0_exit"], tensor_compare)
    if first is None and not exit_values["all_equal"]:
        first = {"stage": "layer0_exit", "part": "outputs"}
    result = {
        "layer0_entry": entry,
        "stages": comparisons,
        "layer0_exit": exit_values,
        "first_observed_difference": first,
        "first_boundary_same_common_inputs_different_outputs": first_same_inputs,
        "unique_first_numeric_operator_identified": False,
        "operator_local_replay_qualified": False,
        "physical_state_replay_qualified": False,
        "scope": (
            "common actual input/output rows at observed module boundaries; full M operands, parameter values, "
            "hidden buffers and workspaces are not fully inventoried"
        ),
    }
    split = compare_out_proj_split(left, right, comparisons, tensor_compare)
    if split is not None:
        result["out_proj_split"] = split
    return result


def load_observation(path):
    import torch

    observation = torch.load(path, map_location="cpu", weights_only=True)
    if observation["schema"] != "gsm-target2-layer0-observation-v1" or any(
        observation[key] for key in ("operator_local_replay_qualified", "physical_state_replay_qualified")
    ):
        raise ValueError("Unexpected layer0 schema or replay qualification")
    if not observation["diagnostic_device_drains"] or not (
        0 < observation["copied_tensor_payload_bytes"] <= observation["tensor_payload_byte_limit"] <= 32 << 20
    ):
        raise ValueError("Missing drains or bounded activation evidence")
    pre = path.with_name(path.name.replace(".layer0.pt", ".pre.pt"))
    if str(pre) != observation["committed_read_snapshot"]:
        raise ValueError("The committed-read snapshot belongs to another execution")
    state, identity = load_qualified(pre)
    if state["target_id"] != 2 or state["computed_prefix"] != 81 or state["target_rows"] != observation["target_rows"]:
        raise ValueError("The live request/Target boundary does not match the observation")
    trace = path.with_name(path.name.split(".target")[0] + ".jsonl")
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    if [event["event_seq"] for event in events] != list(range(1, len(events) + 1)):
        raise ValueError("The native trace is incomplete or reordered")
    matches = [event for event in events if event["event"] == "layer0_snapshot" and event["target_id"] == 2]
    if len(matches) != 1 or Path(matches[0]["path"]) != path:
        raise ValueError("No unique actual layer0 snapshot trace binding")
    inputs = [event for event in events if event["event"] == "target_inputs" and event["target_id"] == 2]
    if len(inputs) != 1:
        raise ValueError("No unique actual Target2 input")
    if (
        observation["target_actual_tokens"] != state["actual_target_tokens"]
        or observation["target_actual_tokens"] != inputs[0]["num_tokens"]
        or observation["target_rows"] != inputs[0]["rows"]
    ):
        raise ValueError("The live input layout and read-state boundary do not match the observation")
    return observation, state, identity, inputs[0]


def same_committed_reads(left, right):
    if left["layers"].keys() != right["layers"].keys():
        return False
    for name, layer in left["layers"].items():
        other = right["layers"][name]
        if layer["kind"] != other["kind"]:
            return False
        a, b = layer["read_state"], other["read_state"]
        pairs = (
            [(a[key], b[key]) for key in ("root_ssm", "committed_conv_history_oldest_first")]
            if "root_ssm" in a
            else [(a[key]["computed_prefix_values"], b[key]["computed_prefix_values"]) for key in ("key", "value")]
        )
        if any(not tensor_difference(x, y)["bytes_equal"] for x, y in pairs):
            return False
    return True


def common_semantics(left, right):
    for inputs in (left, right):
        tokens, rows = inputs["num_tokens"], inputs["rows"]
        if tokens not in (33, 49) or inputs["num_tokens_after_padding"] != tokens or len(rows) != 1:
            raise ValueError("Require actual unpadded native M33/M49 BS1 inputs")
        row = rows[0]
        if (
            not row["tree_verification"]
            or row["computed_prefix_before"] != 81
            or row["query_start"] != 0
            or row["query_end"] != tokens
        ):
            raise ValueError("The actual Target2 tree boundary differs")
        tree = inputs["tree"]
        parents, depths, visibility = (tree[key][0] for key in ("parents", "depths", "visibility"))
        for node in range(1, 33):
            chain, cursor = [], node
            while cursor:
                chain.append(cursor)
                parent = parents[cursor - 1]
                if type(parent) is not int or not 0 <= parent < cursor:
                    raise ValueError("The common query ancestry is cyclic or has a later parent")
                cursor = parent
            visible = [index + 1 for index, allowed in enumerate(visibility[node - 1]) if allowed]
            if visible != list(reversed(chain)) or depths[node - 1] != len(chain):
                raise ValueError("The common query mask/depth differs from its closed ancestry")
            if inputs["input_ids"][node] != tree["tokens"][0][node - 1]:
                raise ValueError("The actual input token differs from its tree node")
    return all(left[key][:33] == right[key][:33] for key in ("input_ids", "positions", "kv_cache_positions")) and all(
        left["tree"][key][0][:32] == right["tree"][key][0][:32] for key in ("tokens", "parents", "depths")
    )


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
    if not all((args.left, args.right, args.output)) or args.output.exists():
        parser.error("--read needs two completed observations and a fresh output")
    ranks = [re.search(r"\.rank([01])\.target2\.layer0\.pt$", path.name) for path in (args.left, args.right)]
    if not all(ranks) or ranks[0][1] != ranks[1][1]:
        raise ValueError("Compare matching real TP ranks")
    import torch

    torch.set_num_threads(1)
    a, sa, ia, ta = load_observation(args.left)
    b, sb, ib, tb = load_observation(args.right)
    if any(ia[key] != ib[key] for key in ("source_index", "prompt_token_ids")) or ia["source_index"] != 6145:
        raise ValueError("Different official question/prompt identities")
    if [ia["budget"], ib["budget"]] not in ([48, 32], [32, 48]):
        raise ValueError("Require the two distinct native N48/N32 arms")
    semantic = common_semantics(ta, tb)
    if not semantic or not same_committed_reads(sa, sb):
        raise ValueError("Common semantic inputs or current committed read values differ before layer0")
    result = compare_observations(a, b)
    result["current_committed_reads_byte_equal"] = True
    result["common_semantic_inputs_equal"] = True
    result["common_query_ancestry_closed"] = True
    result["tp_rank"] = int(ranks[0][1])
    result["identities"] = [
        {key: value for key, value in item.items() if key != "prompt_token_ids"} for item in (ia, ib)
    ]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "first_observed_difference": result["first_observed_difference"],
                "model_calls": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
