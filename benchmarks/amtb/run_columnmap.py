#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Finite8 CSV benchmark and GSM8K research adapter; default performs no I/O."""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import subprocess
import time
from pathlib import Path

RPC = "tree_speculation_status"
STATE_KEYS = ("worker_resident_slots", "pending_count_copies", "pending_draft_tokens")
GSM8K_MAX_TOKEN_CAPS = (512, 1024, 1536)
GSM8K_TEMPLATES = ("question-only", "concise-final-v1")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def oracle_module(filename="generate_columnmap.py"):
    spec = importlib.util.spec_from_file_location("workload_oracle", Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_population(
    request_path, batch_path, oracle, workload="columnmap", max_tokens=512, gsm_template="question-only"
):
    rows, batches = read(request_path), read(batch_path)
    require(type(rows) is list and rows and type(batches) is list and batches, "Nonempty input lists required")
    require(len({r["group"] for r in rows}) == len(rows), "Unique public groups required")
    bygroup = {r["group"]: r for r in rows}
    ordered = [g for b in batches for g in b["groups"]]
    require(len({b["id"] for b in batches}) == len(batches), "Unique cohort IDs required")
    require(
        all(len(b["groups"]) == len(set(b["groups"])) == 8 for b in batches), "Exactly eight unique requests per cohort"
    )
    require(ordered == [r["group"] for r in rows], "Batch order must cover every request exactly once")
    if workload == "gsm8k-natural":
        adapter = oracle_module("gsm8k_adapter.py")
        require(gsm_template in GSM8K_TEMPLATES, "Unknown GSM8K prompt template")
        require(
            type(max_tokens) is int and max_tokens in GSM8K_MAX_TOKEN_CAPS,
            "GSM8K cap must be512/1024/1536",
        )
        cap = adapter.uniform_sampling_cap(rows)
        require(cap == max_tokens, "Explicit GSM8K cap must match the whole population")
        require(len({r["source_split"] for r in rows}) == 1, "Do not mix official GSM8K splits")
        require(len({(r["source_split"], r["source_index"]) for r in rows}) == len(rows), "Duplicate official GSM8K ID")
        for row in rows:
            require(
                row["source_split"] in ("train", "test")
                and type(row["source_index"]) is int
                and row["source_index"] >= 0,
                "Explicit official split and source index required",
            )
            require(
                type(row["text"]) is str
                and row["text"].strip()
                and hashlib.sha256(row["text"].encode("utf8")).hexdigest() == row["question_sha256"],
                "Unchanged question-only text and question hash required",
            )
            require(
                row.get("question_only", True) is (gsm_template == "question-only")
                and not any(
                    k in row for k in ("answer", "reference", "rationale", "oracle", "official_answer_host_only")
                ),
                "References must remain outside model request records",
            )
            require(row.get("prompt_template", "question-only") == gsm_template, "Explicit GSM8K template differs")
            adapter.model_prompt(row)
        return rows, batches, bygroup
    for b in batches:
        require(
            sorted(bygroup[g]["source_row_count"] for g in b["groups"]) == [4, 4, 8, 8, 28, 28, 32, 32],
            "Wrong business mixture",
        )
    for row in rows:
        require(oracle.sha(row["text"]) == row["prompt_sha256"], "Prompt hash mismatch")
        require(
            row["sampling"] == {"temperature": 0, "max_tokens": oracle.CAPS[row["source_row_count"]]},
            "Greedy cap mismatch",
        )
        expected = oracle.expected_csv(row["text"])
        require(expected == oracle.expected_split(row["text"]), "Independent Oracles disagree")
        require(len(expected.splitlines()) - 1 == row["source_row_count"], "Actual CSV row count differs from metadata")
    return rows, batches, bygroup


def identity(llm, role):
    rows = llm.collective_rpc(RPC, timeout=30, kwargs={"synchronize": False})
    require(len(rows) == 2 and {r["rank"] for r in rows} == {0, 1}, "Both TP ranks required")
    capacity = {"STATIC15": 15, "STATIC24": 24, "STATIC32": 32}.get(role, 48)
    for row in rows:
        require(
            row["physical_capacity"] == capacity and row["native_state_slots"] == capacity + 1,
            "Actual native geometry mismatch",
        )
        require(row["amtb"] == ("ON" if role == "ON" else "OFF"), "Actual public switch mismatch")
        require(
            row["profile"] == "finite8_15_32_v1" and row["H"] == 15 and row["pool"] == row["child_topk"] == 64,
            "Common profile/H15/pool64/Top64 required",
        )
        require(row["eager"] is True and row["target_graphs"] == row["tree_graphs"] == 0, "Eager execution required")
        require(row["failed"] is False, "Controller failed")
    return rows


def source_identity(
    worker_rows,
    *,
    source_keys=("loaded_speculator_source", "loaded_builder_source", "loaded_handler_source"),
    additional_files=(),
):
    """Offline identity audit, once before warmup; never a per-step hash."""
    import vllm

    import vllm_ascend

    files = {str(vllm.__file__), str(vllm_ascend.__file__)}
    files.update(str(filename) for filename in additional_files)
    for row in worker_rows:
        files.update(row[key] for key in source_keys)
    result = []
    for filename in sorted(files):
        path = Path(filename).resolve()
        item = {"path": str(path), "sha256": digest(path)}
        probe = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0:
            root, commit = probe.stdout.strip().splitlines()
            status = subprocess.run(
                ["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            item.update(git_commit=commit, tracked_dirty=status.stdout.splitlines())
        else:
            item["git_commit"] = None
        result.append(item)
    return {
        "files": result,
        "core_distribution": importlib.metadata.version("vllm"),
        "plugin_distribution": importlib.metadata.version("vllm-ascend"),
        "core_generated_version": vllm.__version__,
    }


def retire(llm, *, rpc=RPC):
    """Read native ownership first, then synchronize on each worker, never client."""
    start, trace, empty_ranks = time.perf_counter(), [], set()
    require(not llm.llm_engine.has_unfinished_requests(), "Frontend still has unfinished requests")
    for _ in range(8):
        rows = llm.collective_rpc(rpc, timeout=30, kwargs={"synchronize": False})
        require(len(rows) == 2 and {r["rank"] for r in rows} == {0, 1}, "Missing/duplicate TP rank")
        current = set()
        for row in rows:
            counts = row["counts"]
            require(
                row["failed"] is False and all(type(counts[k]) is int and counts[k] >= 0 for k in STATE_KEYS),
                "Invalid native state counters",
            )
            require(
                all(type(counts[k]) is bool for k in ("active_proposal", "unconsumed_proposal")),
                "Publication state must be explicit",
            )
            if not any(counts.values()):
                current.add(row["rank"])
        require(empty_ranks <= current, "A retired rank became live again")
        empty_ranks |= current
        trace.append(rows)
        if len(current) == 2:
            break
        require(time.perf_counter() - start < 5, "Native retirement timed out")
        time.sleep(0.01)
    require(len(empty_ranks) == 2, "Native ownership/pending copies did not retire")
    drained = llm.collective_rpc(rpc, timeout=30, kwargs={"synchronize": True})
    require(len(drained) == 2 and {r["rank"] for r in drained} == {0, 1}, "Drain must cover both TP ranks")
    for row in drained:
        require(row["failed"] is False and not any(row["counts"].values()), "State remains after worker drain")
        require(
            row["native_idle_before_synchronize"] is True and row["native_idle_after_synchronize"] is True,
            "Worker pre/post idle proof required",
        )
        require(row["synchronize_calls"] == 1, "Exactly one worker device synchronization required")
    require(not llm.llm_engine.has_unfinished_requests(), "Frontend became live during retirement")
    return {"wall_s": time.perf_counter() - start, "polls": trace, "both_TP_drain": drained}


def counter_delta(before, after):
    require(
        len(before) == len(after) == 2 and {r["rank"] for r in before} == {r["rank"] for r in after} == {0, 1},
        "Both TP counter snapshots required",
    )
    result = []
    for first, last in zip(sorted(before, key=lambda r: r["rank"]), sorted(after, key=lambda r: r["rank"])):
        a, b = first["counters"], last["counters"]
        require(
            type(a) is dict and type(b) is dict and a.keys() == b.keys(), "Actual bounded runtime counters required"
        )
        delta = {}
        for key in a:
            delta[key] = (
                {k: b[key].get(k, 0) - a[key].get(k, 0) for k in set(a[key]) | set(b[key])}
                if isinstance(a[key], dict)
                else b[key] - a[key]
            )
            values = delta[key].values() if isinstance(delta[key], dict) else [delta[key]]
            require(all(type(v) is int and v >= 0 for v in values), "Lifetime counters cannot reset/decrease")
        ah, bh = first["proposal_r_budget_histogram"], last["proposal_r_budget_histogram"]
        delta["proposal_r_budget_histogram"] = {k: bh.get(k, 0) - ah.get(k, 0) for k in set(ah) | set(bh)}
        require(all(v >= 0 for v in delta["proposal_r_budget_histogram"].values()), "Proposal counters decreased")
        hist = delta["target_r_histogram"]
        require(
            sum(hist.values()) == delta["target_forwards"]
            and sum(int(r) * n for r, n in hist.items()) == delta["target_request_rows"],
            "Target R/count conservation failed",
        )
        require(
            delta["physical_query_rows"] >= delta["logical_query_rows"]
            and delta["physical_request_rows"] >= delta["target_request_rows"],
            "Physical/logical shape counters incompatible",
        )
        result.append(dict(rank=last["rank"], delta=delta))
    require(result[0]["delta"] == result[1]["delta"], "TP counter observations disagree; never add TP totals")
    return result


def render(tokenizer, row):
    content = row["text"]
    if "question_sha256" in row and row.get("prompt_template", "question-only") != "question-only":
        content = oracle_module("gsm8k_adapter.py").model_prompt(row)
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    require(
        type(token_ids) is list and token_ids and all(type(t) is int and t >= 0 for t in token_ids),
        "Chat template must produce one nonempty, flat list of integer token IDs",
    )
    return token_ids


def external_request_ids(llm, internal_ids):
    """Read the native one-to-one mapping while the whole cohort is paused."""
    processor = llm.llm_engine.output_processor
    states = processor.request_states
    require(set(states) == set(internal_ids), "Enqueued request states do not match this cohort")
    external_ids = []
    for internal_id in internal_ids:
        state = states[internal_id]
        external_id = state.external_req_id
        require(
            state.request_id == internal_id
            and state.parent_req is None
            and type(external_id) is str
            and external_id
            and processor.external_req_ids.get(external_id) == [internal_id],
            "Native internal/external request ownership is not one-to-one",
        )
        external_ids.append(external_id)
    require(len(external_ids) == len(set(external_ids)), "Duplicate external request ownership")
    return external_ids


def release(llm, prompts, params, capture=None):
    require(not llm.llm_engine.has_unfinished_requests(), "Cohorts cannot overlap")
    core, paused = llm.llm_engine.engine_core, False
    try:
        core.call_utility("pause_scheduler", "keep", False, False)
        paused = True
        enqueued_at = time.perf_counter()
        internal_ids = list(llm.enqueue(prompts, params, use_tqdm=False))
        if capture is not None:
            capture["internal_ids"] = internal_ids
        require(len(internal_ids) == len(set(internal_ids)) == 8, "Incomplete finite8 enqueue")
        ids = external_request_ids(llm, internal_ids)
        if capture is not None:
            capture["ids"] = ids
            capture["request_id_mapping"] = dict(zip(internal_ids, ids))
        core.call_utility("resume_scheduler")
        paused = False
        outputs = llm.wait_for_completion(use_tqdm=False)
        delivered_at = time.perf_counter()
        if capture is not None:
            capture.update(
                outputs=outputs,
                release_at=enqueued_at,
                delivered_at=delivered_at,
                client_delivery_bound_s=delivered_at - enqueued_at,
            )
        require(len(outputs) == 8 and {o.request_id for o in outputs} == set(ids), "Incomplete output ownership")
        return ids, outputs, enqueued_at, delivered_at
    finally:
        if paused:
            core.call_utility("resume_scheduler")


def run_service(llm, tokenizer, SamplingParams, batches, bygroup, label, service_sink=None):
    start, captured = time.perf_counter(), []
    service = {"label": label, "batches": captured, "completed": False}
    if service_sink is not None:
        service_sink.append(service)
    try:
        for batch in batches:
            batch_start = time.perf_counter()
            before = llm.collective_rpc(RPC, timeout=30, kwargs={"synchronize": False})
            rows = [bygroup[g] for g in batch["groups"]]
            prompts = [{"prompt_token_ids": render(tokenizer, row)} for row in rows]
            params = [SamplingParams(temperature=0, max_tokens=r["sampling"]["max_tokens"]) for r in rows]
            record = {
                "batch": batch["id"],
                "groups": batch["groups"],
                "rendered_input_ids": [p["prompt_token_ids"] for p in prompts],
                "runtime_before_by_TP": before,
            }
            captured.append(record)
            release(llm, prompts, params, capture=record)
            drain = retire(llm)
            record["retirement"] = drain
            record.update(
                counter_deltas_by_TP=counter_delta(before, drain["both_TP_drain"]),
                complete_batch_wall_s=time.perf_counter() - batch_start,
            )
        service["completed"] = True
        return service
    finally:
        service["continuous_hot_wall_s"] = time.perf_counter() - start


def json_value(value):
    """Serialize returned CPU metrics only, after every hot service has ended."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"nonfinite_float": repr(value)}
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "to_dict"):
        return json_value(value.to_dict())
    if dataclasses.is_dataclass(value):
        return {field.name: json_value(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if hasattr(value, "__dict__"):
        return json_value(vars(value))
    raise TypeError(f"Cannot preserve returned metric type {type(value).__name__}")


def returned_request(output):
    return {
        "request_id": output.request_id,
        "prompt": getattr(output, "prompt", None),
        "input_token_ids": list(output.prompt_token_ids) if output.prompt_token_ids is not None else None,
        "finished": getattr(output, "finished", None),
        "metrics": json_value(getattr(output, "metrics", None)),
        "outputs": [
            {
                "index": getattr(answer, "index", None),
                "output_token_ids": list(answer.token_ids),
                "text": answer.text,
                "finish_reason": answer.finish_reason,
                "stop_reason": answer.stop_reason,
                "cumulative_logprob": json_value(getattr(answer, "cumulative_logprob", None)),
                "spec_decode_metrics": json_value(getattr(answer, "spec_decode_metrics", None)),
            }
            for answer in output.outputs
        ],
    }


def raw_services(services):
    return [
        dict(
            service,
            batches=[
                dict(
                    {k: json_value(v) for k, v in batch.items() if k != "outputs"},
                    returned_requests=[returned_request(output) for output in batch.get("outputs", [])],
                )
                for batch in service["batches"]
            ],
        )
        for service in services
    ]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def score_gsm(services, bygroup, oracle_path):
    """Read host answers only after generation and raw evidence export."""
    answers = read(oracle_path)
    require(
        type(answers) is list and len(answers) == len(bygroup) and {r["group"] for r in answers} == set(bygroup),
        "One host Oracle for every question required",
    )
    byanswer = {row["group"]: row for row in answers}
    require(
        all(byanswer[g]["question_sha256"] == row["question_sha256"] for g, row in bygroup.items()),
        "Host Oracle question identity differs",
    )
    require(
        all(
            hashlib.sha256(row["official_answer_host_only"].encode("utf8")).hexdigest() == row["official_answer_sha256"]
            for row in answers
        ),
        "Host Oracle answer hash differs",
    )
    oracle, scores = oracle_module("gsm8k_adapter.py"), []
    for service in services:
        for batch in service["batches"]:
            returned = {row["request_id"]: row for row in batch["returned_requests"]}
            for group, request_id in zip(batch["groups"], batch.get("ids", [])):
                row = returned.get(request_id)
                outputs = row["outputs"] if row else []
                answer = outputs[0] if len(outputs) == 1 else None
                graded = (
                    oracle.score(answer["text"], byanswer[group]["official_answer_host_only"])
                    if answer
                    else {"passed": False, "parse_passed": False, "reason": "missing_or_multiple_completions"}
                )
                scores.append(
                    dict(
                        service=service["label"],
                        group=group,
                        source_index=bygroup[group]["source_index"],
                        numeric_match=graded["passed"],
                        parse_passed=graded["parse_passed"],
                        extraction_method=graded.get("extraction_method"),
                        reason=graded.get("reason"),
                        length_failure=bool(answer and answer["finish_reason"] == "length"),
                        finished_with_stop=bool(
                            row and row["finished"] is True and answer and answer["finish_reason"] == "stop"
                        ),
                    )
                )
    measured = {}
    for row in scores:
        if row["service"].startswith("MEASURE_"):
            measured.setdefault(row["group"], row)
    return {
        "scope": "GSM8K_NATURAL_QUESTION_RESEARCH_ONLY",
        "oracle_sha256": digest(oracle_path),
        "distinct_questions": len(bygroup),
        "scored_measured_questions": len(measured),
        "complete_answer_accuracy": sum(r["numeric_match"] and r["finished_with_stop"] for r in measured.values())
        / len(bygroup),
        "parse_failures": sum(not r["parse_passed"] for r in measured.values()),
        "length_failures": sum(r["length_failure"] for r in measured.values()),
        "mathematical_mismatches": sum(r["parse_passed"] and not r["numeric_match"] for r in measured.values()),
        "missing_measured_questions": len(bygroup) - len(measured),
        "task_failed_questions": len(bygroup)
        - sum(r["numeric_match"] and r["finished_with_stop"] for r in measured.values()),
        "shared_mathematical_errors_allowed": True,
        "per_return_scores": scores,
        "accuracy_population": "first measured answer per original question; technical repeats are not new samples",
    }


def qualify(services, bygroup, oracle, eos_ids, workload="columnmap"):
    reference = {}
    for service in services:
        require(service.get("completed", True) is True, "Service did not complete")
        for batch in service["batches"]:
            returned = batch.get("returned_requests")
            if returned is None:
                returned = [returned_request(output) for output in batch["outputs"]]
            require(
                len(returned) == len(batch["ids"]) == len(set(batch["ids"])) == 8
                and {row["request_id"] for row in returned} == set(batch["ids"]),
                "Complete unique finite8 output ownership required",
            )
            outputs = {row["request_id"]: row for row in returned}
            inputs = batch["rendered_input_ids"]
            require(len(inputs) == len(batch["groups"]) == 8, "Complete input mapping required")
            internal_by_external = {external: internal for internal, external in batch["request_id_mapping"].items()}
            batch["requests"] = []
            for group, external_id, input_ids in zip(batch["groups"], batch["ids"], inputs):
                request, output = bygroup[group], outputs[external_id]
                require(output["input_token_ids"] == input_ids, "Actual rendered input IDs differ")
                require(
                    output["finished"] is True and len(output["outputs"]) == 1, "One completed greedy output required"
                )
                answer = output["outputs"][0]
                token_ids = answer["output_token_ids"]
                require(all(type(token) is int and token >= 0 for token in token_ids), "Full native token IDs required")
                require(answer["finish_reason"] == "stop", "EOS/stop completion required, never cap truncation")
                require(
                    answer["stop_reason"] is None
                    or (type(answer["stop_reason"]) is int and answer["stop_reason"] in eos_ids),
                    "Unexpected stop ID/string",
                )
                terminal = next((i for i, token in enumerate(token_ids) if token in eos_ids), None)
                require(terminal is None or terminal == len(token_ids) - 1, "Tokens follow a terminal EOS")
                require(len(token_ids) <= request["sampling"]["max_tokens"], "Output cap exceeded")
                if workload == "columnmap":
                    require(oracle.grade(request["text"], answer["text"])["passed"], "Exact CSV-to-pipe task failed")
                require(answer["spec_decode_metrics"] is not None, "Actual per-request speculative metrics required")
                value = {
                    "input_token_ids": input_ids,
                    "output_token_ids": token_ids,
                    "text": answer["text"],
                    "finish_reason": answer["finish_reason"],
                    "stop_reason": answer["stop_reason"],
                }
                require(group not in reference or reference[group] == value, "Warm/measured output differs")
                reference[group] = value
                batch["requests"].append(
                    dict(
                        group=group,
                        internal_request_id=internal_by_external[external_id],
                        external_request_id=external_id,
                        returned_output_tokens=len(token_ids),
                        output_tokens_before_terminal=len(token_ids) if terminal is None else terminal,
                        structural_passed=True,
                        exact_task_Oracle_passed=True if workload == "columnmap" else "SCORED_SEPARATELY",
                        terminal_id_observation="NOT_EMITTED" if terminal is None else token_ids[terminal],
                        native_request_finished_latency="NOT_EMITTED",
                        spec_decode_metrics=answer["spec_decode_metrics"],
                        native_request_metrics=output["metrics"],
                        client_batch_delivery_upper_bound_s=batch["client_delivery_bound_s"],
                        **value,
                    )
                )
    return reference


def summarize(services):
    """Aggregate the declared hot window; technical repeats do not add tasks."""
    measured = [service for service in services if service["label"].startswith("MEASURE_")]
    require(measured, "At least one completed measured service is required")
    rows = []
    for service in measured:
        for batch in service["batches"]:
            workers = batch["counter_deltas_by_TP"]
            require(len(workers) == 2 and workers[0]["delta"] == workers[1]["delta"], "Matched TP counters required")
            delta = workers[0]["delta"]  # The two TP ranks describe one execution.
            rows.append(
                dict(
                    repetition=service["label"],
                    cohort=batch["batch"],
                    complete_batch_wall_s=batch["complete_batch_wall_s"],
                    visible_tokens=sum(request["output_tokens_before_terminal"] for request in batch["requests"]),
                    returned_tokens=sum(request["returned_output_tokens"] for request in batch["requests"]),
                    client_batch_delivery_upper_bound_s=batch["client_delivery_bound_s"],
                    target_forwards_including_prefill=delta["target_forwards"],
                    decode_forwards=delta["target_forwards"] - delta["prefill_forwards"],
                    logical_query_rows=delta["logical_query_rows"],
                    physical_query_rows=delta["physical_query_rows"],
                    target_r_histogram=delta["target_r_histogram"],
                    proposal_r_budget_histogram=delta["proposal_r_budget_histogram"],
                )
            )
    wall = sum(service["continuous_hot_wall_s"] for service in measured)
    tokens = sum(row["visible_tokens"] for row in rows)
    require(math.isfinite(wall) and wall > 0, "A finite positive full service wall is required")
    return dict(
        primary_metric="visible_tokens_per_complete_hot_service_second",
        complete_hot_service_wall_s=wall,
        visible_tokens=tokens,
        throughput_tokens_s=tokens / wall,
        distinct_cohorts=len({row["cohort"] for row in rows}),
        technical_repeats=len(measured),
        service_walls_s=[service["continuous_hot_wall_s"] for service in measured],
        cohorts=rows,
        independent_unit="complete cohort, or complete service when comparing a multi-cohort service",
        client_latency_observation="batch delivery upper bound; no invented native finish timestamps",
    )


def execute(args, entry_start):
    require(
        args.model and args.draft and args.requests and args.batches and args.output,
        "Explicit model/draft/data/output required",
    )
    out = Path(args.output)
    require(not out.exists(), "Fresh output directory required")
    require(not args.oracles or args.workload == "gsm8k-natural", "--oracles is only for offline GSM8K scoring")
    require(args.workload != "gsm8k-natural" or args.oracles, "--oracles path required for offline GSM8K scoring")
    gsm_template = getattr(args, "gsm_template", "question-only")
    require(args.workload == "gsm8k-natural" or gsm_template == "question-only", "GSM8K template is GSM8K-only")
    require(
        args.workload == "gsm8k-natural" or args.max_tokens == 512,
        "--max-tokens is GSM8K-only; CSV keeps its declared per-row caps",
    )
    oracle = oracle_module() if args.workload == "columnmap" else None
    rows, batches, bygroup = load_population(
        args.requests, args.batches, oracle, args.workload, args.max_tokens, gsm_template
    )
    input_identity = {str(Path(p).name): digest(p) for p in (args.requests, args.batches)}
    require(1 <= args.warmup_cohorts <= len(batches) and args.repeats >= 1, "Complete warmup/repeat count required")
    # Integration review must confirm these real TreeSpecConfig keys first.
    from vllm import LLM, SamplingParams

    cold_start = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_num_seqs=8,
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
        additional_config={
            "tree_spec_config": {
                "budget": {"STATIC15": 15, "STATIC24": 24, "STATIC32": 32}.get(args.role, 48),
                "candidate_size": 64,
                "amtb": "ON" if args.role == "ON" else "OFF",
                "amtb_profile": "finite8_15_32_v1",
            }
        },
    )
    cold_wall = time.perf_counter() - cold_start
    out.mkdir(parents=True, exist_ok=False)
    services, loaded, sources, eos_identity = [], None, None, None
    raw_path = out / "raw_results.json"

    def preserve_raw():
        raw = {
            "schema": "public-finite8-unqualified-raw-results-v1",
            "workload": args.workload,
            **({"sampling": rows[0]["sampling"]} if args.workload == "gsm8k-natural" else {}),
            "role": args.role,
            "quality_qualified": False,
            "inputs": input_identity,
            "input_requests": rows,
            "loaded_worker_identity": loaded,
            "loaded_source_identity": sources,
            "eos_identity": eos_identity,
            "services": raw_services(services),
            "export_boundary": "outside all hot service timers; before task or cross-role validation",
        }
        write_json(raw_path, raw)
        return raw

    try:
        loaded = identity(llm, args.role)
        audit_start = time.perf_counter()
        sources = source_identity(loaded)
        source_audit_wall = time.perf_counter() - audit_start
        tokenizer = llm.get_tokenizer()
        eos_identity = {
            "renderer": llm.renderer.get_eos_token_id(),
            "generation_config": llm.input_processor.generation_config_fields.get("eos_token_id"),
        }
        eos_ids = set()
        for value in eos_identity.values():
            eos_ids.update([] if value is None else ([value] if type(value) is int else value))
        require(
            eos_ids and all(type(x) is int and x >= 0 for x in eos_ids), "Actual renderer/generation EOS IDs required"
        )
        for row in rows:
            require(
                len(render(tokenizer, row)) + row["sampling"]["max_tokens"] + 49 <= 2048,
                "Input/context admission failed; reject whole population",
            )
            if args.workload == "columnmap":
                require(
                    len(tokenizer.encode(oracle.expected_csv(row["text"]), add_special_tokens=False)) + 1
                    <= row["sampling"]["max_tokens"],
                    "Oracle output cannot fit cap",
                )
        deployment_prepare = time.perf_counter() - entry_start - cold_wall
        run_service(llm, tokenizer, SamplingParams, batches[: args.warmup_cohorts], bygroup, "WARM", services)
        for i in range(args.repeats):
            run_service(llm, tokenizer, SamplingParams, batches, bygroup, f"MEASURE_T{i + 1}", services)
        # Model results/Oracle checking and JSON serialization are outside hot wall.
        raw = preserve_raw()
        validation_start = time.perf_counter()
        task_scores = None
        if args.workload == "gsm8k-natural":
            task_scores = (
                score_gsm(raw["services"], bygroup, args.oracles)
                if args.oracles
                else {"status": "NOT_SCORED_NO_HOST_ORACLES", "distinct_questions": len(rows)}
            )
            write_json(out / "task_scores.json", task_scores)
        reference = qualify(raw["services"], bygroup, oracle, eos_ids, args.workload)
        require(
            input_identity == {str(Path(p).name): digest(p) for p in (args.requests, args.batches)},
            "Input files changed during model execution",
        )
        if args.reference:
            prior = read(args.reference)
            require(
                prior["passed"] is True
                and prior.get("workload", "columnmap") == args.workload
                and prior["inputs"] == input_identity,
                "Reference input identity differs",
            )
            require(prior["reference_outputs"] == reference, "Complete cross-role output IDs/text/finish differ")
        result = {
            "schema": "public-finite8-benchmark-v2",
            "passed": True,
            "role": args.role,
            "workload": args.workload,
            **({"sampling": rows[0]["sampling"]} if args.workload == "gsm8k-natural" else {}),
            "workload_scope": "CSV_COLUMN_MAPPING"
            if args.workload == "columnmap"
            else "GSM8K_NATURAL_QUESTION_RESEARCH_NOT_GENERAL_DEVICE_SUPPORT",
            "distinct_requests": len(rows),
            "technical_repeats": args.repeats,
            "summary": summarize(raw["services"]),
            "all_quality_before_cost_comparison": True,
            "loaded_worker_identity": loaded,
            "loaded_source_identity": sources,
            "offline_source_audit_wall_s": source_audit_wall,
            "primary_metric": "complete_continuous_hot_finite_service_wall",
            "entry_cost_boundary": "one_loaded_engine_multiple_drained_finite_cohorts",
            "inputs": input_identity,
            "cold_initialization_wall_s": cold_wall,
            "deployment_prepare_cold_excluded_wall_s": deployment_prepare,
            "services": raw["services"],
            "raw_results": {"path": raw_path.name, "sha256": digest(raw_path)},
            "task_scores": task_scores,
            "complete_entry_wall_s_before_export": time.perf_counter() - entry_start,
            "eos_identity": dict(eos_identity, effective_ids=sorted(eos_ids)),
            "validation_wall_s": time.perf_counter() - validation_start,
            "reference_outputs": reference,
            "numeric_native_preemptions": "NOT_EMITTED",
            "performance_comparison": "REQUIRES_COMPLETE_MATCHED_OTHER_ROLES",
            "ordered_Target_frame_trace": "NOT_EMITTED_BOUNDED_COUNTERS_ONLY",
            "proposal_R_and_later_Target_R_are_distinct": True,
            "final_product_restore_receipt": {
                "qualified_boundary": "NATIVE_RETIREMENT_AND_BOTH_TP_DRAIN_BEFORE_ENGINE_SHUTDOWN",
                "live_ON_to_OFF_restore_performed": False,
                "ON_and_OFF_startup": "SEPARATE_FRESH_ENGINES",
            },
        }
        write_json(out / "results.json", result)
        return {"passed": True, "output": str(out), "model_run": True, "summary": result["summary"]}
    except BaseException as exc:
        if not raw_path.exists():
            preserve_raw()
        write_json(
            out / "failure.json",
            {
                "passed": False,
                "error": repr(exc),
                "workload": args.workload,
                "raw_results": {"path": raw_path.name, "sha256": digest(raw_path)},
                "task_scores": {"path": "task_scores.json", "sha256": digest(out / "task_scores.json")}
                if (out / "task_scores.json").exists()
                else None,
                "all_quality_before_cost_comparison": False,
            },
        )
        raise
    finally:
        # No client-side device synchronization substitutes for worker retirement.
        llm.llm_engine.engine_core.shutdown()


def main(argv=None):
    entry_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--role", choices=("OFF", "ON", "STATIC15", "STATIC24", "STATIC32"), default="OFF")
    parser.add_argument("--workload", choices=("columnmap", "gsm8k-natural"), default="columnmap")
    parser.add_argument("--gsm-template", choices=GSM8K_TEMPLATES, default="question-only")
    parser.add_argument(
        "--max-tokens",
        type=int,
        choices=GSM8K_MAX_TOKEN_CAPS,
        default=512,
        help="GSM8K-only uniform population cap; CSV retains its per-row caps",
    )
    for name in ("model", "draft", "requests", "batches", "output"):
        parser.add_argument("--" + name)
    parser.add_argument("--reference", help="Optional already-qualified matched-role results.json")
    parser.add_argument("--oracles", help="Host-only GSM8K answers; opened only after generation/raw export")
    parser.add_argument("--warmup-cohorts", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args(argv)
    if not args.run:
        result = {
            "passed": False,
            "status": "DRY_RUN_NOT_EXECUTED",
            "model_calls": 0,
            "input_reads": 0,
            "role": args.role,
            "workload": args.workload,
            "worker_rpc": RPC,
        }
    else:
        result = execute(args, entry_start)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
