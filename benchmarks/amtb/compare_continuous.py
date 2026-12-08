#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only, complete-service OFF/ON comparison; preserve every source raw file.

Pair --reference and --candidate paths by position, then by band/repeat. Technical
repeats do not establish independent samples. No confidence interval is inferred.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import collect_budget_calibration as calibration
import run_columnmap as common
import run_continuous as continuous

require = calibration.require


def frozen(path, digest, input_root):
    path = Path(input_root) / Path(path).name if input_root else Path(path)
    require(path.is_file(), f"Frozen input missing: {path}; use --input-root after relocation")
    require(digest is None or common.digest(path) == digest, f"Frozen input hash changed: {path}")
    return common.read(path)


def distribution(values):
    values = sorted(values)
    require(all(math.isfinite(v) and v >= 0 for v in values), "Invalid client clocks")
    if not values:
        return dict(n=0, mean=None, median=None, p95_nearest_rank=None, maximum=None)
    return dict(
        n=len(values),
        mean=statistics.mean(values),
        median=statistics.median(values),
        p95_nearest_rank=values[math.ceil(0.95 * len(values)) - 1],
        maximum=values[-1],
    )


def validate_window(service, rows, arrivals, duration):
    """Recheck the host cutoff, accepted population and complete drain clock."""
    window = service["injection_window"]
    required = {
        "duration_s",
        "ended",
        "cutoff_observed_s",
        "cutoff_observation_delay_s",
        "accepted_requests",
        "completed_requests",
        "client_outstanding_ids",
        "not_injected_groups",
        "due_not_injected_groups",
        "future_arrival_groups",
        "source_exhausted",
        "chunk_visible_returned_token_ids_including_terminal",
        "accepted_set_complete_wall_s",
        "post_window_complete_drain_s",
    }
    require(required <= window.keys(), "Incomplete injection-window accounting")
    require(
        type(duration) in (int, float)
        and math.isfinite(duration)
        and duration > 0
        and window["duration_s"] == duration
        and window["ended"] is True,
        "Declared injection window changed",
    )
    records, hot = service["requests"], service["complete_hot_wall_s"]
    require(
        duration <= window["cutoff_observed_s"] <= hot
        and math.isclose(window["cutoff_observation_delay_s"], window["cutoff_observed_s"] - duration, abs_tol=1e-8)
        and math.isclose(window["accepted_set_complete_wall_s"], hot, abs_tol=1e-8)
        and math.isclose(window["post_window_complete_drain_s"], hot - duration, abs_tol=1e-8),
        "Injection-window cutoff/drain clock changed",
    )
    require(
        all(
            0 <= r["scheduled_arrival_s"] <= r["enqueue_started_s"] < duration
            and r["enqueue_started_s"] <= r["enqueue_s"]
            for r in records
        ),
        "Request was injected outside the declared window",
    )
    count = len(records)
    pending = rows[count:]
    due = [r["group"] for index, r in enumerate(pending, count) if arrivals is None or arrivals[index] < duration]
    future = [
        r["group"] for index, r in enumerate(pending, count) if arrivals is not None and arrivals[index] >= duration
    ]
    require(
        window["accepted_requests"] == count
        and window["completed_requests"] == sum(r["finished_s"] < duration for r in records)
        and window["client_outstanding_ids"] == sorted(r["external_id"] for r in records if r["finished_s"] >= duration)
        and window["not_injected_groups"] == [r["group"] for r in pending]
        and window["due_not_injected_groups"] == due
        and window["future_arrival_groups"] == future
        and window["source_exhausted"] is (not pending),
        "Injection-window accepted/outstanding/waiting population changed",
    )
    require(
        window["chunk_visible_returned_token_ids_including_terminal"]
        == sum(len(r.get("window_visible_token_ids", ())) for r in records)
        and all(not r.get("window_visible_token_ids") or r["first_chunk_s"] < duration for r in records)
        and all(
            r.get("window_visible_token_ids", []) == r["output"]["outputs"][0]["output_token_ids"]
            for r in records
            if r["finished_s"] < duration
        ),
        "Injection-window chunk observations changed",
    )


def service_result(service, rows, eos, reference, capacity, adaptive, *, window_s=None, arrivals=None):
    count = len(service["requests"])
    window = service.get("injection_window")
    require((window is None) == (window_s is None), "Declared injection-window mode changed")
    require(
        (count > 0 or window is not None) and service["submitted"] == count, "Accepted/completed request count changed"
    )
    require(service["not_submitted_groups"] == [r["group"] for r in rows[count:]], "Unsubmitted population changed")
    signatures, passed = calibration.output_signature(service, rows[: service["submitted"]], eos)
    require(passed, "Full IDs/EOS/CSV qualification failed")
    continuous.qualify_service(service, rows, eos, reference)  # Recompute token totals, never trust saved summaries.
    if window is not None:
        validate_window(service, rows, arrivals, window_s)
    require(calibration.native_drained(service), "Native TP drain failed")
    before, after = service["runtime_before_by_TP"], service["retirement"]["both_TP_drain"]
    deltas = common.counter_delta(before, after)
    require(deltas == service["counter_deltas_by_TP"], "Saved/recomputed TP counters disagree")
    before, after = sorted(before, key=lambda r: r["rank"]), sorted(after, key=lambda r: r["rank"])
    phases = {}
    for key in ("prefill_proposal_r_budget_histogram", "decode_proposal_r_budget_histogram"):
        histograms = [calibration.hist_delta(a, b, key) for a, b in zip(before, after)]
        require(histograms[0] == histograms[1], "TP proposal observations disagree")
        phases[key] = histograms[0]
    consumed = {}
    if adaptive:
        histograms = [
            calibration.hist_delta(a["continuous_lifecycle"], b["continuous_lifecycle"], "target_budget_histogram")
            for a, b in zip(before, after)
        ]
        require(histograms[0] == histograms[1], "TP consumed-budget observations disagree")
        consumed = histograms[0]
    counters = deltas[0]["delta"]  # Both TP observations agree; never add them.
    require(counters["prefill_forwards"] == count, "One complete isolated prefill per request required")
    input_tokens = sum(len(s[0]) for s in signatures.values())
    query = input_tokens + (capacity + 1) * (counters["target_request_rows"] - count)
    if adaptive:
        require(sum(consumed.values()) == counters["target_request_rows"], "Consumed R/N count mismatch")
        query = input_tokens + sum((int(k.split("/")[1]) + 1) * v for k, v in consumed.items()) - count
    require(query == counters["logical_query_rows"], "Actual consumed N/query conservation failed")
    hot, delivered = service["complete_hot_wall_s"], service["client_all_delivered_s"]
    require(
        math.isfinite(hot)
        and hot > 0
        and (0 < delivered <= hot if count else delivered == 0)
        and 0 <= service["retirement"]["wall_s"] <= hot - delivered,
        "Invalid complete hot/delivery/drain clock",
    )
    for record in service["requests"]:
        require(
            record["output"]["input_token_ids"]
            and all(type(t) is int and t >= 0 for t in record["output"]["input_token_ids"])
            and record["external_id"] == f"{service['label']}/{record['group']}",
            "Nonempty complete input/output IDs required",
        )
        require(
            0
            <= record["scheduled_arrival_s"]
            <= record["enqueue_s"]
            <= record["first_chunk_s"]
            <= record["finished_s"]
            <= delivered,
            "Client clock order changed",
        )
        for key, end, start in (
            ("latency_s", "finished_s", "enqueue_s"),
            ("arrival_latency_s", "finished_s", "scheduled_arrival_s"),
            ("ingress_delay_s", "enqueue_s", "scheduled_arrival_s"),
        ):
            require(
                math.isclose(record[key], record[end] - record[start], abs_tol=1e-8),
                "Client latency does not match timestamps",
            )
    summary = continuous.summarize(service)
    summary.update(
        client_all_delivered_s=delivered,
        retirement_wall_s=service["retirement"]["wall_s"],
        input_tokens=input_tokens,
        counters=counters,
        consumed_r_n_histogram=consumed,
        native_capacity=capacity,
        query_padding_rows=counters["physical_query_rows"] - query,
        client_latency={
            key: distribution([r[key] for r in service["requests"]])
            for key in ("latency_s", "arrival_latency_s", "ingress_delay_s")
        },
        **phases,
    )
    return summary, signatures


def reclaim_policy(raw, identity):
    """Validate policy differences before comparing shared physical resources."""
    limits, args = identity["resource_limits"], raw["args"]
    if "live_reclaim_enabled" not in limits:
        return None
    enabled = limits["live_reclaim_enabled"]
    require(type(enabled) is bool, "Reclaim identity enable must be a bool")
    fixed, profile = args.get("fixed_budget"), args.get("calibration_profile")
    require(not (fixed is not None and profile), "Fixed and profile controls conflict")
    require(args["amtb"] == "ON" or not enabled, "Native OFF cannot enable reclaim")
    require(not enabled or profile or fixed is not None, "Enabled reclaim needs a profile or fixed calibration")
    control = "auto" if enabled and profile else "fixed_calibration" if enabled else "disabled"
    for worker in raw["loaded_worker_identity"]:
        require(
            type(worker.get("live_reclaim_enabled")) is bool
            and worker["live_reclaim_enabled"] is enabled
            and worker.get("live_reclaim_control_mode") == control,
            "Worker reclaim enable/control mode is missing, invalid or inconsistent",
        )
        if args["amtb"] == "ON":
            require(worker["continuous_lifecycle"].get("fixed_budget") == fixed, "Worker fixed/profile action differs")
    return dict(enabled=enabled, control_mode=control)


def load_arm(path, mode, input_root, reference):
    raw = common.read(path)
    require(
        raw["schema"] == "continuous-tree-raw-v2" and raw["args"]["amtb"] == mode,
        "Expected public continuous OFF/ON raw",
    )
    require(raw.get("execution_mode", "tree") == "tree", "Target-only is a separate reference")
    identity, args = calibration.actual_identity(raw), raw["args"]
    reclaim = reclaim_policy(raw, identity)
    limits = identity["resource_limits"]
    require(
        args.get("num_gpu_blocks") is None or limits.get("num_blocks") == args["num_gpu_blocks"],
        "Actual state pool differs from the explicit resource limit",
    )
    require(
        all(limits[key] == args[arg] for key, arg in (("max_model_len", "context"), ("max_num_seqs", "max_num_seqs"))),
        "Actual context/maxseq differs from requested controls",
    )
    capacities = {r["physical_capacity"] for r in raw["loaded_worker_identity"]}
    require(len(capacities) == 1, "TP physical capacities disagree")
    capacity = capacities.pop()
    require(capacity in (15, 24, 32, 48) and (mode != "ON" or capacity == 48), "Unsupported native capacity")
    require(
        all(r["native_state_slots"] == capacity + 1 for r in raw["loaded_worker_identity"]),
        "Native state-slot geometry changed",
    )
    require(
        capacity == args["native_budget"] and limits["max_tree_budget"] == (args.get("hard_budget_cap") or capacity),
        "Actual physical capacity/hard cap differs from controls",
    )
    eos = set(raw["eos_identity"]["effective_ids"])
    require(eos and all(type(t) is int and t >= 0 for t in eos), "Actual EOS identity required")
    plans, services = {}, {}
    for plan in raw["load_plan"]:
        require(plan["label"] not in plans, "Duplicate external load band")
        rows = frozen(plan["request_file"], plan["request_file_sha256"], input_root)
        require(rows and len({r["group"] for r in rows}) == len(rows), "Unique frozen requests required")
        arrivals = (
            frozen(plan["arrival_file"], plan["arrival_file_sha256"], input_root) if plan["arrival_file"] else None
        )
        require(
            arrivals is None
            or len(arrivals) == len(rows)
            and [dict(group=r["group"], at_s=r["at_s"]) for r in arrivals]
            == [dict(group=r["group"], at_s=t) for r, t in zip(rows, plan["arrivals"])],
            "Frozen external arrival program changed",
        )
        plans[plan["label"]] = (plan, rows)
    warm_rows = (
        frozen(args["warmup_file"], None, input_root) if args.get("warmup_file") else next(iter(plans.values()))[1]
    )
    warm = raw["warmup_services"]
    require(len(warm) == 1, "One complete warmup required")
    warm_summary, warm_signature = service_result(
        warm[0], warm_rows[: args["warmup_requests"]], eos, reference, capacity, mode == "ON"
    )
    for service in raw["services"]:
        key = service["band"], service["repeat"]
        require(key not in services, "Duplicate band/repeat service")
        plan, rows = plans[key[0]]
        require(service["request_file_sha256"] == plan["request_file_sha256"], "Service population hash changed")
        require(service["mode"] == ("open" if plan["arrivals"] is not None else "closed"), "Arrival mode changed")
        require(
            all(
                r["calibration_identity"] == identity
                for r in service["runtime_before_by_TP"] + service["retirement"]["both_TP_drain"]
            ),
            "Service runtime identity changed",
        )
        for record, index in zip(service["requests"], range(len(rows))):
            if plan["arrivals"] is not None:
                require(record["scheduled_arrival_s"] == plan["arrivals"][index], "External arrival time changed")
        summary, signatures = service_result(
            service,
            rows,
            eos,
            reference,
            capacity,
            mode == "ON",
            window_s=args.get("injection_window"),
            arrivals=plan["arrivals"],
        )
        require(
            all(1 <= int(r) <= args["max_num_seqs"] for r in summary["counters"]["target_r_histogram"]),
            "Actual Target R exceeds deployment capacity",
        )
        require(
            all(0 <= int(k.split("/")[1]) <= limits["max_tree_budget"] for k in summary["consumed_r_n_histogram"]),
            "Consumed N exceeds the actual hard cap",
        )
        services[key] = service, summary, signatures
    require(
        set(services) == {(band, repeat) for band in plans for repeat in range(args["repeats"])},
        "Incomplete measured service matrix",
    )
    controls = {
        key: args.get(key)
        for key in ("max_num_seqs", "context", "num_gpu_blocks", "amtb_profile", "warmup_requests", "injection_window")
    }
    controls["gpu_memory_utilization"] = args.get("gpu_memory_utilization", 0.85)
    return dict(
        path=str(path),
        sha256=common.digest(path),
        identity=identity,
        controls=controls,
        plans=plans,
        services=services,
        eos=raw["eos_identity"],
        warmup=warm_summary,
        warm_signature=warm_signature,
        cold_load_and_ready_s=raw["cold_load_and_ready_s"],
        native_capacity=capacity,
        sources=raw["loaded_source_identity"],
        action_configuration={
            k: args.get(k) for k in ("tree_backend", "fixed_budget", "calibration_profile", "hard_budget_cap")
        },
        reclaim_policy=reclaim,
    )


def totals(summaries):
    result = {key: sum(s[key] for s in summaries) for key in ("request_count", "output_tokens", "complete_hot_wall_s")}
    result["token_per_s"] = result["output_tokens"] / result["complete_hot_wall_s"]
    return result


def effect(reference, candidate):
    return dict(
        hot_wall_reduction_fraction=1 - candidate["complete_hot_wall_s"] / reference["complete_hot_wall_s"],
        token_per_s_gain_fraction=candidate["token_per_s"] / reference["token_per_s"] - 1,
    )


def compare(reference_paths, candidate_paths, input_root=None):
    require(len(reference_paths) == len(candidate_paths) > 0, "Pair raw paths by position")
    report, known_outputs, contract, seen = dict(pairs=[], raw_pairs=[], bands={}), {}, None, set()
    for reference_path, candidate_path in zip(reference_paths, candidate_paths):
        left, right = [
            load_arm(p, mode, input_root, known_outputs)
            for p, mode in ((reference_path, "OFF"), (candidate_path, "ON"))
        ]
        for arm in (left, right):
            require(arm["sha256"] not in seen, "A raw file was supplied twice; do not duplicate observations")
            seen.add(arm["sha256"])
            identity = arm["identity"]
            same = {k: v for k, v in identity.items() if k != "resource_limits"}
            resources = {
                k: v
                for k, v in identity["resource_limits"].items()
                if k not in ("num_blocks", "max_tree_budget", "live_reclaim_enabled")
            }
            sources = {k: v for k, v in arm["sources"].items() if k != "files"}
            sources["sha256"] = sorted(r["sha256"] for r in arm["sources"]["files"])
            actual = same, resources, arm["controls"], arm["eos"], sources
            require(contract is None or contract == actual, "Source/runtime/EOS/external resource contract changed")
            contract = actual
        require(left["warm_signature"] == right["warm_signature"], "Warmup inputs/outputs changed")
        require(left["services"].keys() == right["services"].keys(), "Measured service pairing changed")
        report["raw_pairs"].append(
            {
                name: {
                    k: arm[k]
                    for k in (
                        "path",
                        "sha256",
                        "identity",
                        "controls",
                        "native_capacity",
                        "action_configuration",
                        "warmup",
                        "cold_load_and_ready_s",
                    )
                }
                for name, arm in (("reference", left), ("candidate", right))
            }
        )
        report["raw_pairs"][-1]["resource_differences"] = {
            k: [left["identity"]["resource_limits"][k], right["identity"]["resource_limits"][k]]
            for k in ("num_blocks", "max_tree_budget")
            if left["identity"]["resource_limits"].get(k) != right["identity"]["resource_limits"].get(k)
        }
        for key, (ls, lm, li) in left["services"].items():
            rs, rm, ri = right["services"][key]
            lp, rp = left["plans"][key[0]][0], right["plans"][key[0]][0]
            require(ls["label"] == rs["label"], "Explicit service labels differ")
            require(
                all(lp[k] == rp[k] for k in ("request_file_sha256", "arrival_file_sha256", "arrivals", "concurrency")),
                "Offered requests/arrival program/concurrency changed",
            )
            window = ls.get("injection_window") is not None or rs.get("injection_window") is not None
            equal = li == ri
            require(window or equal, "Finite-population inputs/outputs differ; no equal-work benefit")
            pair = dict(
                raw_pair=len(report["raw_pairs"]) - 1,
                band=key[0],
                repeat=key[1],
                reference=lm,
                candidate=rm,
                population_sha256=lp["request_file_sha256"],
                population_seeds=sorted({r["seed"] for r in left["plans"][key[0]][1] if "seed" in r}, key=str),
                accepted_groups={
                    arm: [r["group"] for r in s["requests"]] for arm, s in (("reference", ls), ("candidate", rs))
                },
                equal_accepted_work=equal,
                arrival_mode=ls["mode"],
                primary_eligible=not window and equal and ls["mode"] == "closed",
                effect=None,
                interpretation=(
                    "window: accepted populations may differ; excluded from primary totals"
                    if window
                    else "open: complete equal external work; elapsed time includes arrival gaps; "
                    "excluded from primary closed-loop totals"
                    if ls["mode"] == "open"
                    else "closed: complete equal external work; descriptive service pair"
                ),
            )
            if not window and equal:
                pair["effect"] = effect(lm, rm)
            report["pairs"].append(pair)
    for band in sorted({p["band"] for p in report["pairs"]}):
        pairs = [p for p in report["pairs"] if p["band"] == band and p["effect"] is not None]
        if pairs:
            left, right = [totals([p[arm] for p in pairs]) for arm in ("reference", "candidate")]
            report["bands"][band] = dict(
                paired_services=len(pairs),
                n_distinct_populations=len({p["population_sha256"] for p in pairs}),
                primary_eligible=all(p["primary_eligible"] for p in pairs),
                arrival_modes=sorted({p["arrival_mode"] for p in pairs}),
                reference=left,
                candidate=right,
                effect=effect(left, right),
            )
    pairs = [p for p in report["pairs"] if p["primary_eligible"]]
    report["primary_totals"] = None
    if pairs:
        left, right = [totals([p[arm] for p in pairs]) for arm in ("reference", "candidate")]
        report["primary_totals"] = dict(reference=left, candidate=right, effect=effect(left, right))
    report.update(
        schema="continuous-tree-comparison-v1",
        independent_n=None,
        confidence_interval=None,
        n_definition="Distinct frozen input hashes per band; technical repeats do not establish independent clusters.",
        memory_utilization_basis="Recorded args or pinned constant0.85; legacy raw has no independent observation.",
        limitations="Only closed-loop equal-work services enter primary totals. Open-loop full-service "
        "effects include external arrival gaps and do not establish saturated throughput. "
        "No ITL, state release, calibration completeness "
        "or deployment qualification inferred. Warmup file content has no recorded hash in legacy raw.",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--input-root", type=Path, help="Relocate recorded input basenames; verify frozen hashes")
    parser.add_argument("--output", type=Path, required=True, help="New JSON summary; never overwrite raw or a summary")
    args = parser.parse_args(argv)
    require(not args.output.exists(), "Fresh summary path required")
    report = compare(args.reference, args.candidate, args.input_root)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
