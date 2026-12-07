#!/usr/bin/env python3
"""Offline same-N diagnostic reader. Default does no input reads/model calls.

Run only after root confirms both arms exited and CPU analysis is appropriate.
The read-state comparison is observational, never an independent state replay.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

FIELDS = (
    "source_index",
    "question_sha256",
    "prompt_token_ids",
    "output_token_ids",
    "text",
    "finish_reason",
    "stop_reason",
)
EXPECTED_HEAD = "aa5c717cba182c90ec53e23f44b9be2dd19224cb"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def events(path):
    result = [json.loads(line) for line in Path(path).read_text().splitlines()]
    require([row["event_seq"] for row in result] == list(range(1, len(result) + 1)), "Non-contiguous event sequence")
    return result


def first_difference(left, right):
    return next(
        (
            index
            for index in range(max(len(left), len(right)))
            if index >= min(len(left), len(right)) or left[index] != right[index]
        ),
        None,
    )


def validate_budget(rows, mode):
    live, slot_generations, pending, completed, built = {}, {}, {}, {}, {}
    published = set()
    counts = dict(builds=0, publications=0, consumptions=0, skipped_publications=0)
    phases, consumes, retired_pending = {}, [], []
    require(
        rows[0]["event"] == "installed" and rows[-1]["event"] == "restored", "Audit did not install/restore completely"
    )
    require(rows[0]["mode"] == mode, "Budget audit arm differs")
    for row in rows:
        require(row["diagnostic_only"] is True and row["event"] != "failure", "Failed/non-diagnostic audit")
        event, phase = row["event"], row["phase"]
        if event == "phase":
            require(not live and not pending and phase in ("UNTRACED", "TRACED"), "Phase changed before retirement")
        elif event == "request_add":
            req, slot, generation = row["request_id"], row["slot"], row["slot_generation"]
            require(
                not live and generation == slot_generations.get(slot, 0) + 1,
                "Request/slot generation reused incorrectly",
            )
            live[req] = [req, slot, generation]
            slot_generations[slot] = generation
            phases.setdefault(phase, []).append(req)
        elif event in ("build", "proposal_complete", "publication", "target_consume"):
            owner = row["owner"]
            require(live.get(owner[0]) == owner, "Event belongs to another live slot generation")
            if event == "build":
                number = row["proposal_id"]
                require(
                    number not in built
                    and row["actual_num_nodes"] == [15]
                    and row["physical_C"] == 48
                    and row["kernel_call"]["selection_budget"] == 15
                    and row["builds"] == 1,
                    "Actual builder action/layout differs from N15/C48",
                )
                built[number] = row
                counts["builds"] += 1
            elif event == "proposal_complete":
                number = row["proposal_id"]
                require(
                    number not in completed and row["returned_physical_shape"] == [1, 48],
                    "Proposal return contract differs",
                )
                require(
                    row["skipped"] == (row["requested_draft_steps"] == 0)
                    and row["builds"] == int(not row["skipped"])
                    and (number in built) == (not row["skipped"]),
                    "Skip/build evidence differs",
                )
                completed[number] = row
            elif event == "publication":
                number, count = row["proposal_id"], row["published_N"]
                proposal = completed.get(number)
                require(
                    proposal is not None and proposal["owner"] == owner and owner[0] not in pending,
                    "Publication owner/pending mismatch",
                )
                require(number not in published, "Proposal published more than once")
                require(
                    count == (0 if proposal["skipped"] else 15) and row["physical_C"] == 48,
                    "Publication does not match the actually built or empty action",
                )
                require(
                    row["publication_kind"] == ("skip_empty" if count == 0 else "built_tree"), "Wrong publication kind"
                )
                pending[owner[0]] = dict(owner=owner, proposal_id=number, count=count)
                published.add(number)
                counts["publications"] += 1
                counts["skipped_publications"] += int(count == 0)
            else:
                count = row["actual_N"]
                require(row["physical_C"] == 48, "Target physical capacity changed")
                if row["prefill"]:
                    require(
                        count == 0 and owner[0] not in pending and row["publication"] is None,
                        "Prefill inherited a pending tree",
                    )
                else:
                    publication = pending.pop(owner[0], None)
                    require(
                        publication is not None and row["publication"] == publication and count == publication["count"],
                        "Actual Target consumed a different publication",
                    )
                    require(
                        count in (0, 15) and row["actual_M"] == count + 1, "Actual N/M is not 15/16 or native skip0/1"
                    )
                    if mode == "on":
                        consumed = row["controller_last_consumed"]
                        require(
                            (
                                not consumed
                                if count == 0
                                else len(consumed) == 1 and consumed[0][:3] == owner and consumed[0][-1] == count
                            ),
                            "Controller completed-consumption evidence differs from actual Target",
                        )
                    counts["consumptions"] += 1
                consumes.append(row)
        elif event == "request_remove":
            req = row["request_id"]
            old = live.pop(req, None)
            require((None if old is None else old[1:]) == row["previous_owner"], "Native removal retired another owner")
            actual = pending.pop(req, None)
            require(actual == row["retired_pending"], "Retired pending publication differs")
            if actual is not None:
                retired_pending.append(actual)
    require(
        not live
        and not pending
        and set(phases) == {"UNTRACED", "TRACED"}
        and all(len(value) == 1 for value in phases.values()),
        "Incomplete single-request phases/retirement",
    )
    require(
        counts["builds"] > 0
        and counts["consumptions"] > 0
        and counts["builds"] == counts["publications"] - counts["skipped_publications"],
        "Incomplete build/publication coverage",
    )
    require(published == set(completed), "Completed proposal was never published")
    return dict(
        counts=counts,
        phases=phases,
        consumes=consumes,
        retired_unconsumed_publications=retired_pending,
        loaded_sources=rows[0]["loaded_sources"],
        real_build_publish_consume_qualified=True,
    )


def validate_ordered(rows, output, budget):
    additions = [row for row in rows if row["event"] == "request_add"]
    require(
        len(additions) == 1 and additions[0]["request_id"] in output["internal_external_request_ids"],
        "Trace client ownership differs",
    )
    addition = additions[0]
    inputs, samples, commits, bindings = {}, {}, {}, {}
    audited = [row for row in budget["consumes"] if row["phase"] == "TRACED"]
    for row in rows:
        kind = row["event"]
        if kind == "target_inputs":
            number = row["target_id"]
            require(
                number not in inputs and len(row["rows"]) == 1 and 1 <= number <= len(audited),
                "Invalid ordered Target identity",
            )
            consumer, actual = row["rows"][0], audited[number - 1]
            require(
                consumer["request_id"] == addition["request_id"]
                and consumer["slot"] == addition["slot"]
                and consumer["slot_generation"] == addition["slot_generation"],
                "Ordered Target slot generation differs",
            )
            require(
                actual["owner"][:2] == [consumer["request_id"], consumer["slot"]]
                and actual["actual_N"] == consumer["scheduled_nonroot_nodes"]
                and actual["actual_M"] == row["num_tokens"],
                "Ordered Target differs from independent budget audit",
            )
            if consumer["publication"] is not None:
                published = consumer["publication"]
                require(
                    published["slot"] == consumer["slot"]
                    and published["slot_generation"] == consumer["slot_generation"]
                    and published["published_nonroot_nodes"] == consumer["scheduled_nonroot_nodes"],
                    "Trace consumes stale publication",
                )
            inputs[number] = row
        elif kind == "sample":
            number = row["target_id"]
            require(number in inputs and number not in samples, "Sample has no unique earlier Target")
            require(
                len(row["rows"]) == 1
                and all(
                    row["rows"][0][key] == inputs[number]["rows"][0][key]
                    for key in (
                        "request_id",
                        "slot",
                        "slot_generation",
                        "row_in_batch",
                        "output_offset_before",
                        "query_start",
                        "query_end",
                        "logit_start",
                        "logit_end",
                        "publication",
                    )
                ),
                "Sample belongs to another Target row/owner",
            )
            samples[number] = row
        elif kind == "commit":
            number = row["target_id"]
            sample = samples.get(number)
            require(
                sample is not None and number not in commits and row["sample_event_seq"] == sample["event_seq"],
                "Commit/sample ordering differs",
            )
            consumer = sample["rows"][0]
            require(row["slots"] == [consumer["slot"]], "Actual commit uses another slot")
            count = sample["num_sampled"][0]
            path = [] if sample["acceptance"] is None else sample["acceptance"]["path_node_ids"][0]
            expected = [0, *path[: count - 1]] if consumer["tree_verification"] else [0]
            require(
                len(expected) == count and len(consumer["token_links"]) == count, "Accepted path does not span sample"
            )
            if consumer["tree_verification"]:
                require(row["previous_num_sampled"] == [count], "Tree commit count differs from actual sample")
                require(
                    row["previous_path"][0][: count - 1] == path[: count - 1],
                    "Native committed path differs from verifier acceptance",
                )
            for index, (node, link) in enumerate(zip(expected, consumer["token_links"])):
                logit = consumer["logit_start"] + node
                offset = consumer["output_offset_before"] + index
                require(
                    link["output_offset"] == offset
                    and link["target_logit_row"] == logit
                    and link["token_id"] == sample["sampled_token_ids"][0][index]
                    and link["token_id"] == sample["target_top4"]["argmax"][logit],
                    "Output/logit link differs",
                )
                query = inputs[number]["logits_indices"][logit]
                require(
                    link["target_query_row"] == query and consumer["query_start"] <= query < consumer["query_end"],
                    "Output uses another Target query",
                )
                require(
                    link["source_node_id"] == (node if consumer["tree_verification"] else None)
                    and (not consumer["tree_verification"] or query == consumer["query_start"] + node),
                    "Accepted predictor is not its actual tree node",
                )
                require(offset not in bindings, "Output offset committed twice")
                if offset < len(output["output_token_ids"]):
                    require(
                        link["token_id"] == output["output_token_ids"][offset],
                        "Committed token differs from full client output",
                    )
                bindings[offset] = dict(
                    target_id=number,
                    sample_event_seq=sample["event_seq"],
                    commit_event_seq=row["event_seq"],
                    slot=consumer["slot"],
                    slot_generation=consumer["slot_generation"],
                    **link,
                    top4_ids=sample["target_top4"]["ids"][logit],
                    top4_values=sample["target_top4"]["values"][logit],
                )
            commits[number] = row
    require(set(inputs) == set(samples) == set(commits), "Recorded Target/sample/commit interval is incomplete")
    require(
        all(offset in bindings for offset in range(min(97, len(output["output_token_ids"])))),
        "Missing committed output in declared observation interval",
    )
    return dict(
        inputs=inputs,
        bindings=bindings,
        target_count=len(inputs),
        linked_output_count=len(bindings),
        slot_generation=addition["slot_generation"],
        ordered_connection_qualified=True,
    )


def semantic_operands(target):
    require(
        target["target_id"] == 2
        and target["num_tokens"] == target["num_tokens_after_padding"] == 16
        and len(target["rows"]) == 1,
        "Target2 is not real unpadded BS1 M16",
    )
    row, tree = target["rows"][0], target["tree"]
    require(
        row["tree_verification"]
        and row["scheduled_nonroot_nodes"] == 15
        and row["query_start"] == 0
        and row["query_end"] == 16
        and row["computed_prefix_before"] == 81,
        "Target2 committed boundary/action differs",
    )
    require(tree["num_nodes"] == [15], "Actual Target2 tree num_nodes differs")
    result = {key: target[key][:16] for key in ("input_ids", "positions", "kv_cache_positions", "logits_indices")}
    require(all(len(result[key]) == 16 for key in result), "Semantic Target rows are incomplete")
    result.update({key: tree[key][0][:15] for key in ("tokens", "parents", "depths")})
    result["visibility"] = [values[:15] for values in tree["visibility"][0][:15]]
    for node in range(1, 16):
        chain, cursor = [], node
        while cursor:
            chain.append(cursor)
            parent = result["parents"][cursor - 1]
            require(type(parent) is int and 0 <= parent < cursor, "Non-ancestral tree parent")
            cursor = parent
        visible = [index + 1 for index, flag in enumerate(result["visibility"][node - 1]) if flag]
        require(
            visible == list(reversed(chain)) and result["depths"][node - 1] == len(chain),
            "Mask/depth violates ancestor closure",
        )
        require(result["input_ids"][node] == result["tokens"][node - 1], "Target token differs from its tree node")
    return result


def tensor_difference(left, right):
    import torch

    same = left.shape == right.shape and left.dtype == right.dtype
    result = dict(
        same_shape_dtype=same,
        shapes=[list(left.shape), list(right.shape)],
        dtypes=[str(left.dtype), str(right.dtype)],
        bytes_equal=False,
    )
    if not same:
        return result
    a, b = left.contiguous(), right.contiguous()
    ab, bb = a.view(torch.uint8).reshape(-1), b.view(torch.uint8).reshape(-1)
    result["bytes_equal"] = bool(torch.equal(ab, bb))
    result["bytes_per_arm"] = a.numel() * a.element_size()
    if not result["bytes_equal"]:
        result["different_values"] = int(torch.count_nonzero(a != b))
        result["max_absolute_difference"] = float((a.float() - b.float()).abs().max()) if a.numel() else 0.0
        result["different_bytes"] = int(torch.count_nonzero(ab != bb))
        for start in range(0, ab.numel(), 65536):
            indices = (ab[start : start + 65536] != bb[start : start + 65536]).nonzero().reshape(-1)
            if indices.numel():
                result["first_different_byte_offset"] = start + int(indices[0])
                break
    return result


def compare_states(left, right):
    require(left["layers"].keys() == right["layers"].keys(), "Actual Target layer inventory differs")
    components, physical = [], []
    order = lambda name: (int(re.search(r"\.layers\.(\d+)\.", name)[1]), name)
    for name in sorted(left["layers"], key=order):
        a, b = left["layers"][name], right["layers"][name]
        require(a["kind"] == b["kind"], "Actual layer read-state kind differs")
        a, b = a["read_state"], b["read_state"]
        if "root_ssm" in a:
            require(
                all(value["all_nonroot_initial_reads_produced_within_this_target"] for value in (a, b)),
                "Unqualified GDN initial reads",
            )
            tensors = [(key, a[key], b[key]) for key in ("root_ssm", "committed_conv_history_oldest_first")]
            fields = (
                "root_ssm_page",
                "conv_page",
                "conv_source_columns",
                "consumer_route",
                "ssm_cache_shape",
                "ssm_cache_stride",
                "conv_cache_shape",
                "conv_cache_stride",
            )
            physical.append(dict(layer=name, observations=[{key: value[key] for key in fields} for value in (a, b)]))
        else:
            tensors = [
                (key, a[key]["computed_prefix_values"], b[key]["computed_prefix_values"]) for key in ("key", "value")
            ]
            require(
                all(value[key]["computed_prefix_length"] == 81 for value in (a, b) for key in ("key", "value")),
                "KV prefix is not semantic positions0..80",
            )
            fields = ("physical_pages", "computed_prefix_length", "kernel_block_size", "cache_shape", "cache_stride")
            physical.append(
                dict(
                    layer=name,
                    observations=[
                        {key: {field: value[key][field] for field in fields} for key in ("key", "value")}
                        for value in (a, b)
                    ],
                )
            )
        components.extend(dict(layer=name, component=key, **tensor_difference(x, y)) for key, x, y in tensors)
    request = {}
    for key in (
        "num_computed_tokens",
        "total_len",
        "last_sampled_tokens",
        "previous_num_sampled",
        "accepted_state_cursor",
    ):
        request[key] = tensor_difference(left["request_state"][key], right["request_state"][key])
    counts = [int(value["request_state"]["previous_num_sampled"].reshape(-1)[0]) for value in (left, right)]
    request["accepted_previous_path"] = tensor_difference(
        left["request_state"]["previous_path"][:, : max(0, counts[0] - 1)],
        right["request_state"]["previous_path"][:, : max(0, counts[1] - 1)],
    )
    require(len(components) == 128, "Unexpected real state component inventory")
    return dict(
        component_count=len(components),
        compared_bytes_per_arm=sum(value.get("bytes_per_arm", 0) for value in components),
        all_logical_existing_read_state_bytes_equal=all(value["bytes_equal"] for value in components),
        all_semantically_used_request_state_bytes_equal=all(value["bytes_equal"] for value in request.values()),
        first_different_component=next((value for value in components if not value["bytes_equal"]), None),
        components=components,
        request_state=request,
        physical_locations_and_layouts=physical,
        physical_page_or_unused_padding_equality_required=False,
        independent_state_replay_qualified=False,
    )


def read_arm(directory, mode, exit_path):
    report, raw = read_json(directory / "diagnostic.json"), read_json(directory / "raw_outputs.json")
    require(read_json(exit_path)["exit_code"] == 0, "Diagnostic process did not exit successfully")
    require(
        report["schema"] == "gsm-same-N15-C48-diagnostic-v1"
        and report["mode"] == mode
        and report["source_index"] == 6145
        and report["physical_C"] == 48
        and report["logical_N"] == 15
        and report["shared_num_blocks"] == 2176
        and report["configured_max_num_seqs"] == 8
        and report["diagnostic_only"]
        and not report["performance_run"]
        and not report["physical_state_replay_qualified"]
        and not report["layer0_M33_M49_observer_enabled"],
        "Different diagnostic contract",
    )
    require(report["same_engine_ordered_trace_output_equal"], "Additional ordered observer changed output")
    require(
        set(raw) == {"UNTRACED", "TRACED"} and all(raw[phase] == report["results"][phase] for phase in raw),
        "Raw/report results differ",
    )
    require(all(raw["UNTRACED"][key] == raw["TRACED"][key] for key in FIELDS), "Same-engine complete output differs")
    for phase, output in raw.items():
        require(len(output["output_token_ids"]) == output["output_token_count"], "Full output length differs")
        drains = output["native_retirement_and_both_tp_drain"]["both_TP_drain"]
        require(
            {value["rank"] for value in drains} == {0, 1}
            and all(
                not value["failed"]
                and not any(value["counts"].values())
                and value["native_idle_before_synchronize"]
                and value["native_idle_after_synchronize"]
                and value["synchronize_calls"] == 1
                for value in drains
            ),
            "Native retirement/drain missing",
        )
    ranks = []
    require({value["rank"] for value in report["audit_final"]} == {0, 1}, "Missing final TP receipts")
    for rank in (0, 1):
        budget_rows = events(directory / f"same_budget.rank{rank}.jsonl")
        budget = validate_budget(budget_rows, mode)
        final = next(value for value in report["audit_final"] if value["rank"] == rank)
        require(
            final["restored"]
            and not final["failed"]
            and final["live_requests"] == final["pending"] == 0
            and all(final[key] == value for key, value in budget["counts"].items()),
            "Final audit counters/retirement differ",
        )
        trace_rows = events(directory / f"target_commit.rank{rank}.jsonl")
        require(trace_rows[-1]["event"] == "restored", "Ordered wrappers did not restore")
        ordered = validate_ordered(trace_rows, raw["TRACED"], budget)
        semantic = semantic_operands(ordered["inputs"][2])
        snapshots = [value for value in trace_rows if value["event"] == "physical_snapshot" and value["target_id"] == 2]
        require(
            len(snapshots) == 1 and not snapshots[0]["physical_state_replay_qualified"],
            "No unique observational snapshot",
        )
        require(
            Path(snapshots[0]["path"]).resolve() == (directory / f"target_commit.rank{rank}.target2.pre.pt").resolve(),
            "Snapshot path differs",
        )
        ranks.append(
            dict(budget=budget, ordered=ordered, semantic=semantic, snapshot=snapshots[0], trace_install=trace_rows[0])
        )
    return dict(report=report, raw=raw, ranks=ranks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--on", type=Path)
    parser.add_argument("--native-exit", type=Path)
    parser.add_argument("--on-exit", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.read:
        print(json.dumps(dict(status="DRY_RUN_NOT_READ", input_reads=0, tensor_reads=0, model_calls=0)))
        return 0
    if not all((args.source, args.manifest, args.native, args.on, args.output)) or args.output.exists():
        parser.error("--read requires frozen source/manifest, two completed arms and fresh output")
    import torch

    torch.set_num_threads(1)
    manifest = read_json(args.manifest)
    actual_head = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    require(actual_head == manifest["source_commit"] == EXPECTED_HEAD, "Frozen source identity differs")
    for filename, digest in manifest["new_diagnostic_files"].items():
        require(
            hashlib.sha256((args.source / filename).read_bytes()).hexdigest() == digest,
            "Diagnostic file differs from measured manifest",
        )
    arms = []
    for directory, mode, exit_path in ((args.native, "native", args.native_exit), (args.on, "on", args.on_exit)):
        exit_path = exit_path or directory.parent.parent / "records" / f"{directory.name}_EXIT.json"
        arms.append(read_arm(directory, mode, exit_path))
    left, right = arms
    expected_audit = args.source / "benchmarks/amtb/diagnostic_same_budget.py"
    expected_trace = args.source / "vllm_ascend/worker/v2/spec_decode/tree/diagnostic_trace.py"
    for arm in arms:
        require(
            {value["rank"] for value in arm["report"]["audit_installed"]} == {0, 1},
            "Missing live audit source receipts",
        )
        for value in arm["report"]["audit_installed"]:
            require(
                Path(value["source_file"]).resolve() == expected_audit.resolve()
                and value["source_sha256"]
                == manifest["new_diagnostic_files"]["benchmarks/amtb/diagnostic_same_budget.py"],
                "Worker did not load the measured frozen audit implementation",
            )
        for observed in arm["ranks"]:
            value = observed["trace_install"]
            require(
                value["event"] == "installed"
                and value["max_output_offset"] == 96
                and value["snapshot_target_ids"] == [2]
                and not value["layer0_target2"]
                and Path(value["source_file"]).resolve() == expected_trace.resolve()
                and value["source_sha256"]
                == manifest["new_diagnostic_files"]["vllm_ascend/worker/v2/spec_decode/tree/diagnostic_trace.py"],
                "Ordered observer source/window differs",
            )
    configs = [dict(value["report"]["configuration"]) for value in arms]
    trees = [value.pop("additional_config")["tree_spec_config"].copy() for value in configs]
    require(
        configs[0] == configs[1]
        and trees[0].pop("amtb") == "OFF"
        and trees[1].pop("amtb") == "ON"
        and trees[1].pop("amtb_fixed_budget") == 15
        and trees[0] == trees[1]
        and trees[0]["amtb_profile"] == "continuous_v2",
        "Arm configuration differs outside declared controller",
    )
    source_sets = [value["ranks"][rank]["budget"]["loaded_sources"] for value in arms for rank in (0, 1)]
    require(all(value == source_sets[0] for value in source_sets), "Actual loaded production/core source differs")
    for value in source_sets[0].values():
        require(
            hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest() == value["sha256"],
            "Loaded source changed since capture",
        )
    effective_eos, eos_sources = None, []
    for name in ("config.json", "generation_config.json"):
        path = Path(configs[0]["model"]) / name
        if path.exists():
            require(path.stat().st_size <= 262144, "Unexpectedly large model metadata; no weight reads permitted")
            data = path.read_bytes()
            token = json.loads(data).get("eos_token_id")
            if token is not None:
                effective_eos = token if isinstance(token, list) else [token]
                eos_sources.append(
                    dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), eos_token_ids=effective_eos)
                )
    require(
        effective_eos and all(type(value) is int for value in effective_eos), "Effective default EOS IDs not available"
    )
    output_checks = []
    for arm in arms:
        phase_checks = {}
        for phase, output in arm["raw"].items():
            ids = output["output_token_ids"]
            phase_checks[phase] = dict(
                tokens=len(ids),
                finish_reason=output["finish_reason"],
                stop_reason=output["stop_reason"],
                last_token_id=ids[-1] if ids else None,
                native_eos_finish_complete=bool(ids and ids[-1] in effective_eos and output["finish_reason"] == "stop"),
                both_TP_native_retirement_and_drain=True,
            )
        output_checks.append(
            dict(
                mode=arm["report"]["mode"],
                additional_ordered_observer_full_output_equal=True,
                audit_already_present_in_both_phases=True,
                phases=phase_checks,
            )
        )
    complete = all(
        left["raw"][phase][key] == right["raw"][phase][key] for phase in ("UNTRACED", "TRACED") for key in FIELDS
    )
    offset = first_difference(left["raw"]["TRACED"]["output_token_ids"], right["raw"]["TRACED"]["output_token_ids"])
    ranks = []
    for rank in (0, 1):
        observations = [arm["ranks"][rank] for arm in arms]
        states = []
        for arm, observed in zip(arms, observations):
            state = torch.load(observed["snapshot"]["path"], map_location="cpu", weights_only=True)
            target = observed["ordered"]["inputs"][2]
            require(
                state["target_id"] == 2
                and state["computed_prefix"] == 81
                and state["actual_target_tokens"] == 16
                and state["target_rows"] == target["rows"]
                and state["request_ids"] == [target["rows"][0]["request_id"]]
                and state["slot_indices"] == [target["rows"][0]["slot"]]
                and state["diagnostic_device_drain_before_and_after"]
                and not state["physical_state_replay_qualified"]
                and state["copied_tensor_payload_bytes"] == observed["snapshot"]["copied_tensor_payload_bytes"]
                and state["copied_tensor_payload_bytes"] <= state["tensor_payload_byte_limit"] <= 128 << 20,
                "Snapshot boundary/ownership/payload qualification differs",
            )
            for key in ("input_ids", "positions", "kv_cache_positions"):
                require(
                    state[key].tolist()[:16] == target[key][:16], "Snapshot semantic input differs from actual Target"
                )
            states.append(state)
        ranks.append(
            dict(
                rank=rank,
                budget_audit=[
                    {
                        key: observed["budget"][key]
                        for key in ("counts", "real_build_publish_consume_qualified", "retired_unconsumed_publications")
                    }
                    for observed in observations
                ],
                ordered_connection=[
                    {
                        key: observed["ordered"][key]
                        for key in (
                            "target_count",
                            "linked_output_count",
                            "slot_generation",
                            "ordered_connection_qualified",
                        )
                    }
                    for observed in observations
                ],
                Target2_semantic_operands_equal=observations[0]["semantic"] == observations[1]["semantic"],
                Target2_actual_read_state=compare_states(*states),
                first_output_difference_bindings=None
                if offset is None
                else [observed["ordered"]["bindings"].get(offset) for observed in observations],
            )
        )
        del states
    result = dict(
        schema="gsm-same-N15-independent-reader-v1",
        source_commit=actual_head,
        complete_cross_arm_fields_equal=complete,
        all_four_native_EOS_finishes_valid=all(
            phase["native_eos_finish_complete"] for check in output_checks for phase in check["phases"].values()
        ),
        first_different_output_offset=offset,
        output_checks=output_checks,
        effective_default_eos_sources=eos_sources,
        ranks=ranks,
        input_reads_permitted_only_after_both_exits=True,
        model_calls=0,
        weight_tensor_reads=0,
        diagnostic_only=True,
        performance_run=False,
        physical_state_replay_qualified=False,
        unique_numerical_root_cause_proven=False,
        GSM_qualified_speed_gain=None,
        scope=(
            "one6145 BS1 N15/C48 trace; UNTRACED includes audit; "
            "Target2 snapshot is observational, not independently restored state"
        ),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(args.output),
                complete_cross_arm_fields_equal=complete,
                first_different_output_offset=offset,
                Target2_read_state_equal=[
                    value["Target2_actual_read_state"]["all_logical_existing_read_state_bytes_equal"] for value in ranks
                ],
                model_calls=0,
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
