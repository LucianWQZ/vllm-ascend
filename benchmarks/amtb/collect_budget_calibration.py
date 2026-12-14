#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, deployment-time calibration through the continuous service runner.

The caller owns the assigned TP2 pair. This tool never selects devices, runs
parallel model jobs, retries failed populations, or samples customer traffic.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import calibrate_budgets as reduction
import run_columnmap as common


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def hist_delta(before, after, key):
    a, b = before[key], after[key]
    result = {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b)}
    require(all(type(v) is int and v >= 0 for v in result.values()), "Runtime counters decreased")
    return {k: v for k, v in result.items() if v}


def output_signature(service, inputs, eos_ids, reference=None):
    """Return all output work and one strict qualification flag, without filtering."""
    require(service["completed"] and not service["client_outstanding_ids"], "Incomplete calibration service")
    records = service["requests"]
    require([r["group"] for r in records] == [r["group"] for r in inputs], "Calibration population changed")
    signatures, passed = {}, True
    gsm_rows = ["question_sha256" in row for row in inputs]
    require(all(gsm_rows) or not any(gsm_rows), "Mixed workloads cannot qualify")
    is_gsm = bool(inputs) and all(gsm_rows)
    if is_gsm:
        common.oracle_module("gsm8k_adapter.py").validate_service_inputs(inputs)
    # The independent CSV truth check remains mandatory. GSM mathematics is
    # scored separately offline and never filters complete work or references.
    grader = common.oracle_module()
    for record, source in zip(records, inputs):
        output = record.get("output")
        if output is None or len(output["outputs"]) != 1:
            passed = False
            continue
        answer = output["outputs"][0]
        ids = answer["output_token_ids"]
        terminal = next((i for i, token in enumerate(ids) if token in eos_ids), None)
        signatures[source["group"]] = (
            output["input_token_ids"],
            answer["output_token_ids"],
            answer["text"],
            answer["finish_reason"],
            answer["stop_reason"],
        )
        passed &= (
            output["finished"] is True
            and answer["finish_reason"] == "stop"
            and bool(ids)
            and all(type(token) is int and token >= 0 for token in ids)
            and (not is_gsm or terminal is not None)
            and (terminal is None or terminal == len(ids) - 1)
            and (
                answer["stop_reason"] is None or type(answer["stop_reason"]) is int and answer["stop_reason"] in eos_ids
            )
            and len(ids) <= source["sampling"]["max_tokens"]
            and output["input_token_ids"] == record["rendered_input_ids"]
            and (is_gsm or grader.grade(source["text"], answer["text"])["passed"])
        )
    if reference is not None:
        passed &= signatures == reference
    return signatures, bool(passed)


def native_drained(service):
    rows = service["retirement"]["both_TP_drain"]
    require(len(rows) == 2 and {r["rank"] for r in rows} == {0, 1}, "Missing TP drain")
    return all(
        r["failed"] is False
        and not any(r["counts"].values())
        and r["native_idle_before_synchronize"] is True
        and r["native_idle_after_synchronize"] is True
        and r["synchronize_calls"] == 1
        for r in rows
    )


def actual_identity(raw):
    rows = sorted(raw["loaded_worker_identity"], key=lambda r: r["rank"])
    require(len(rows) == 2 and [r["rank"] for r in rows] == [0, 1], "Both actual TP identities required")
    identity = rows[0].get("calibration_identity")
    require(
        isinstance(identity, dict) and rows[1].get("calibration_identity") == identity, "Actual identities disagree"
    )
    if "tree_backend" in raw.get("args", {}):
        validate_backend_workers(raw)
    return identity


def validate_backend_workers(raw):
    """Check active implementation, independently of the common source union."""
    module = reduction.calibration_module()
    backend = module.tree_backend(raw["args"]["tree_backend"])
    for row in raw["loaded_worker_identity"]:
        backend.validate_worker(row)


def same_reference_implementation(reference, candidate):
    """Allow only the declared role differences; do not relax source identity.

    The native quality reference uses its real mixed-prefill execution. Fixed
    AMTB candidates isolate prefill. Source, runtime, workload and numerical
    identities must match; each role's physical limits are checked separately.
    """
    a = {k: v for k, v in reference.items() if k != "resource_limits"}
    b = {k: v for k, v in candidate.items() if k != "resource_limits"}
    if a.get("execution_mode") != b.get("execution_mode"):
        if (a.get("execution_mode"), b.get("execution_mode")) != (
            "eager-synchronous-native-prefill",
            "eager-synchronous-isolated-complete-prefill",
        ):
            return False
        b["execution_mode"] = a["execution_mode"]
    return a == b


def launch(argv, output, remaining, journal):
    """Own one child session; a deadline terminates only this registered group."""
    start = time.monotonic()
    process, pending_signal, interruptible = None, None, False

    def on_signal(signum, _frame):
        nonlocal pending_signal
        pending_signal = signum
        # Popen must finish registering its child before an exception can
        # unwind it. A signal in that short window is handled immediately below.
        if interruptible:
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(128 + signum)

    def stop_owned_session():
        if process is None or process.returncode is not None:
            return
        # Keep the leader unreaped until teardown. Its PID cannot be reused,
        # including when it has exited but still owns live worker descendants.
        try:
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            require(os.getpgid(process.pid) == process.pid, "Calibration child changed process ownership")
            os.killpg(process.pid, signal.SIGTERM)
            time.sleep(1)
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=30)

    with (output / "process.log").open("x") as log:
        previous = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            journal.update(pid=process.pid, pgid=process.pid, argv=argv, status="running")
            interruptible = True
            if pending_signal is not None:
                on_signal(pending_signal, None)
            write(output / "process.json", journal)
            while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                delay = remaining - (time.monotonic() - start)
                if delay <= 0:
                    raise subprocess.TimeoutExpired(argv, remaining)
                time.sleep(min(delay, 0.05))
            # Even a successful runner may leave descendants. Tear down while
            # its unreaped leader still anchors the registered process group.
            stop_owned_session()
            code = process.returncode
            journal.update(
                status="complete" if code == 0 else "failed", exit_code=code, process_wall_s=time.monotonic() - start
            )
            write(output / "process.json", journal)
            require(code == 0, "Calibration model process failed; inspect its retained log before retrying")
        except BaseException as error:
            interruptible = False
            timed_out = isinstance(error, subprocess.TimeoutExpired)
            journal.update(
                status="deadline_exceeded" if timed_out else "interrupted" if pending_signal else "failed",
                error=f"{type(error).__name__}: {error}",
                process_wall_s=time.monotonic() - start,
            )
            try:
                write(output / "process.json", journal)
            finally:
                stop_owned_session()
            journal["process_wall_s"] = time.monotonic() - start
            write(output / "process.json", journal)
            if timed_out:
                raise TimeoutError("Calibration deadline reached; no further models will start") from None
            raise
        finally:
            interruptible = False
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return read(output / "service" / "raw_results.json")


def collect(args):
    module = reduction.calibration_module()
    plan = read(args.plan)
    target_numerics = getattr(args, "target_numerics", "native")
    require(
        target_numerics
        in (
            "native",
            "qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4",
            "qwen3_5_fixed64_ba16_norm16_qs1_ref_v5",
            "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6",
        ),
        "Unknown common Target numerical implementation",
    )
    backend = module.tree_backend(plan.get("backend", "megatree"))
    live_reclaim = plan.get("live_reclaim", False)
    require(type(live_reclaim) is bool, "live_reclaim must be a bool")
    require(not live_reclaim or backend.name == "megatree", "Live reclaim calibration requires MegaTree")
    lifecycle_profile = plan.get("lifecycle_profile", "continuous_v2")
    require(lifecycle_profile in ("continuous_v2", *module.SMALL_C15_PROFILES), "Unsupported calibration lifecycle")
    small = lifecycle_profile in module.SMALL_C15_PROFILES
    packed = lifecycle_profile == module.PACKED_C15_PROFILE
    capacity = plan.get("storage_capacity", 15 if small else 48)
    require(
        type(capacity) is int and capacity == (15 if small else 48),
        "Calibration physical capacity differs from its explicit lifecycle",
    )
    require(not live_reclaim or capacity == 48, "Small C15 does not support live reclaim")
    caps = backend.capabilities(capacity, lifecycle_profile=lifecycle_profile)
    require(
        type(plan["context"]) is int and plan["context"] == 2048,
        "The current continuous interface is limited to context2048",
    )
    require(
        type(plan["max_num_seqs"]) is int and 1 <= plan["max_num_seqs"] <= caps.max_requests,
        "Unsupported continuous request capacity",
    )
    requested_pool_blocks = plan.get("num_gpu_blocks")
    pool_blocks = requested_pool_blocks
    native_pool_safety_blocks = plan.get("native_pool_safety_blocks", 2 if requested_pool_blocks is None else 0)
    require(
        type(native_pool_safety_blocks) is int and 0 <= native_pool_safety_blocks <= 2,
        "native_pool_safety_blocks must be an integer in0..2 for this backend",
    )
    require(
        requested_pool_blocks is None or native_pool_safety_blocks == 0,
        "Explicit num_gpu_blocks is exact; native_pool_safety_blocks must be0",
    )
    require(
        pool_blocks is None or type(pool_blocks) is int and pool_blocks > 0,
        "Positive integer num_gpu_blocks required",
    )
    budgets = plan.get("budgets", list(caps.budgets))
    require(budgets and len(budgets) == len(set(budgets)), "Unique calibration candidates required")
    reference_budget = plan.get("reference_budget", capacity)
    hard_budget_cap = plan.get("hard_budget_cap", capacity)
    require(not packed or hard_budget_cap == 15, "Packed C15 startup15 requires hard cap15")
    for budget in (*budgets, plan["fallback_budget"]):
        caps.plan(budget)
    native_caps = module.tree_backend().capabilities(7 if reference_budget == 7 else 48)
    native_caps.plan(reference_budget)
    (caps if small else native_caps).plan(hard_budget_cap)
    require(
        all(budget <= hard_budget_cap for budget in (*budgets, plan["fallback_budget"], reference_budget)),
        "Candidates, fallback and reference_budget must not exceed hard_budget_cap; set reference_budget explicitly",
    )
    require(plan["fallback_budget"] in budgets, "Known conservative fallback must be measured")
    if small:
        require(plan["fallback_budget"] == (15 if packed else 7), "C15 fallback differs from its explicit lifecycle")
    online_policy = plan.get("online_policy")
    if online_policy is not None:
        expected_policy = (
            {"default_budget": 15, "small_budget": 7, "minimum_requests": 5, "minimum_observations": 2}
            if packed
            else {"anchor_budget": 7, "upshift_budget": 15, "minimum_observations": 2}
        )
        require(
            small and online_policy == expected_policy,
            "Online calibration requires the explicit policy for its C15 lifecycle",
        )
        require(
            set(budgets) == {7, 15} and plan["fallback_budget"] == (15 if packed else 7),
            "Both C15 online actions and its explicit fallback must be measured",
        )
    # Every fixed candidate uses the declared physical C. A narrower reference can
    # have a larger natural pool that is not safe for that physical layout.
    require(
        requested_pool_blocks is not None or reference_budget == capacity,
        "Automatic pool calibration requires the same native reference capacity; "
        "set an explicit safe num_gpu_blocks for a narrower native reference",
    )
    require(len(budgets) + 1 <= args.max_model_loads, "Calibration model-load bound is too small")
    require(args.max_seconds > 0 and args.max_services > 0, "Finite positive calibration bounds required")
    require(0 < args.max_seconds < float("inf"), "Finite calibration deadline required")
    repeats = plan.get("repeats", 1)
    require(type(repeats) is int and repeats >= 1, "Positive repeat count required")
    bands, loads, populations, population_hashes = [], [], {}, {}
    for item in plan["loads"]:
        filename = (args.plan.parent / item["requests"]).resolve()
        inputs = read(filename)
        band = item.get("band")
        name = band["name"] if band is not None else item["label"]
        require(name not in populations and inputs, "Unique nonempty calibration populations required")
        require(
            type(item["concurrency"]) is int and 1 <= item["concurrency"] <= plan["max_num_seqs"],
            "Invalid external calibration concurrency",
        )
        if band is not None:
            bands.append(module.LoadBand(**band))
        else:
            require(
                capacity == 15 and online_policy is not None,
                "Additional complete-cost observations require the explicit C15 online plan",
            )
        loads.append(
            dict(
                label=name,
                requests=str(filename),
                concurrency=item["concurrency"],
                **({"arrivals": str((args.plan.parent / item["arrivals"]).resolve())} if item.get("arrivals") else {}),
                **({"phase": item["phase"]} if item.get("phase") else {}),
            )
        )
        populations[name] = inputs
        population_hashes[name] = hashlib.sha256(filename.read_bytes()).hexdigest()
    module.validate_load_bands(bands, plan["max_num_seqs"], plan["context"])
    require(
        all(band.min_context == 0 and band.max_context == 2048 for band in bands),
        "The current collector requires context range0..2048; narrow context bands are not calibrated",
    )
    warmup_count = plan.get("warmup_requests", 8)
    warmup_path = (args.plan.parent / plan["warmup_file"]).resolve() if plan.get("warmup_file") else None
    warmup_inputs = read(warmup_path) if warmup_path is not None else populations[loads[0]["label"]]
    require(
        type(warmup_count) is int and 1 <= warmup_count <= len(warmup_inputs),
        "Invalid isolated warmup population size",
    )
    service_calls = (len(loads) * repeats + 1) * (len(budgets) + 1)
    require(loads and service_calls <= args.max_services, "Service-call bound exceeded")
    runner = Path(__file__).with_name("run_continuous.py")
    if not args.run:
        return {
            "model_loaded": False,
            "target_numerics": target_numerics,
            "backend": backend.name,
            "lifecycle_profile": lifecycle_profile,
            "storage_capacity": capacity,
            "loads": loads,
            "budgets": budgets,
            "reference_budget": reference_budget,
            "hard_budget_cap": hard_budget_cap,
            "num_gpu_blocks": pool_blocks,
            "pool_resolution": "explicit" if requested_pool_blocks is not None else f"native_reference{capacity}",
            "native_pool_safety_blocks": native_pool_safety_blocks,
            "runner_available": runner.is_file(),
            "model_loads": len(budgets) + 1,
            "measured_services": sum(load.get("phase") != "warmup" for load in loads) * repeats * (len(budgets) + 1),
            "total_service_calls_including_warmup": service_calls,
        }
    require(runner.is_file(), "The actual continuous runner must be installed beside this collector")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "load_plan.json", loads)
    state = {
        "plan": plan,
        "target_numerics": target_numerics,
        "reference_budget": reference_budget,
        "hard_budget_cap": hard_budget_cap,
        "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "calibration_pool": {
            "requested_mode": "explicit" if requested_pool_blocks is not None else f"native_reference{capacity}",
            "requested_num_gpu_blocks": requested_pool_blocks,
            "resolved_num_gpu_blocks": pool_blocks,
            "native_pool_safety_blocks": native_pool_safety_blocks,
            "native_reference_purpose": "capacity-discovery-and-output-quality-only",
        },
        "runs": [],
        "complete": False,
        "limits": {
            "wall_seconds": args.max_seconds,
            "model_loads": args.max_model_loads,
            "service_calls_including_warmup": args.max_services,
        },
    }
    start, samples, reference, identity, reference_identity = time.monotonic(), [], {}, None, None
    observations, rewarm_references = [], {}
    reference_warmup = None
    reference_load_plan, reference_eos = None, None
    try:
        for budget in (None, *budgets):
            remaining = args.max_seconds - (time.monotonic() - start)
            require(remaining > 0, "Calibration exhausted its total deadline")
            job = args.output / ("native_reference" if budget is None else f"fixed_{budget}")
            job.mkdir()
            argv = [
                sys.executable,
                str(runner),
                "--run",
                "--model",
                plan["model"],
                "--draft",
                plan["draft"],
                "--amtb",
                "OFF" if budget is None else "ON",
                "--amtb-profile",
                lifecycle_profile,
                "--target-numerics",
                target_numerics,
                "--tree-backend",
                "megatree" if budget is None else backend.name,
                "--native-budget",
                str(reference_budget if budget is None else capacity),
                "--output",
                str(job / "service"),
                "--load-plan",
                str(args.output / "load_plan.json"),
                "--context",
                str(plan["context"]),
                "--max-num-seqs",
                str(plan["max_num_seqs"]),
                "--concurrency",
                str(max(load["concurrency"] for load in loads)),
                "--warmup-requests",
                str(plan.get("warmup_requests", 8)),
                "--repeats",
                str(repeats),
                "--timeout",
                str(min(plan.get("service_timeout", 600), remaining)),
            ]
            if plan.get("ascend_log_path") is not None:
                argv.extend(("--ascend-log-path", str(plan["ascend_log_path"])))
            if warmup_path is not None:
                argv.extend(("--warmup-file", str(warmup_path)))
            if budget is not None:
                argv.extend(("--fixed-budget", str(budget), "--hard-budget-cap", str(hard_budget_cap)))
                if live_reclaim:
                    argv.append("--live-reclaim")
            if pool_blocks is not None:
                argv.extend(("--num-gpu-blocks", str(pool_blocks)))
            journal = {"budget": budget, "remaining_deadline_s": remaining}
            state["runs"].append(journal)
            write(args.output / "collection_state.json", state)
            raw = launch(argv, job, remaining, journal)
            discovered = actual_identity(raw)
            require(
                discovered["runtime_versions"].get("target_numerics", "native") == target_numerics,
                "Actual common Target numerical implementation differs from the calibration request",
            )
            limits = discovered["resource_limits"]
            require(
                limits["max_model_len"] == plan["context"]
                and limits["max_num_seqs"] == plan["max_num_seqs"]
                and limits["max_tree_budget"] == (reference_budget if budget is None else hard_budget_cap)
                and (pool_blocks is None or limits.get("num_blocks") == pool_blocks),
                "Actual calibration resource limits differ from the plan",
            )
            if budget is None and requested_pool_blocks is None:
                # actual_identity already required equal TP0/1 identities. Use
                # the native planner's real common pool, never npu-smi or a
                # copied profile identity. Every following fresh worker still
                # validates this explicit limit against its own byte profile.
                resolved_pool = limits.get("num_blocks")
                require(
                    type(resolved_pool) is int and resolved_pool > 0,
                    "Native reference must expose its actual positive pool",
                )
                # The native run is a quality oracle, not a cost sample. Keep
                # its real identity/raw untouched; every costed candidate runs
                # at the exact, smaller pool and supplies its actual identity.
                pool_blocks = resolved_pool - native_pool_safety_blocks
                require(pool_blocks > 0, "Native pool does not cover the startup safety margin")
                state["calibration_pool"].update(
                    native_reference_num_gpu_blocks=resolved_pool,
                    resolved_num_gpu_blocks=pool_blocks,
                    native_reference_raw=str(job / "service" / "raw_results.json"),
                )
                write(args.output / "collection_state.json", state)
            if budget is None:
                state["calibration_pool"]["native_reference_num_gpu_blocks"] = limits["num_blocks"]
            else:
                state["calibration_pool"]["actual_candidate_num_gpu_blocks"] = limits["num_blocks"]
            eos_ids = raw.get("eos_identity", {}).get("effective_ids")
            require(
                eos_ids and all(type(token) is int and token >= 0 for token in eos_ids),
                "Actual renderer/generation EOS identities required",
            )
            warmup = raw["warmup_services"]
            rewarm_loads = [load for _ in range(repeats) for load in loads if load.get("phase") == "warmup"]
            require(len(warmup) == 1 + len(rewarm_loads), "All complete isolated warm services are required")
            warm_signature, warm_passed = output_signature(
                warmup[0],
                warmup_inputs[:warmup_count],
                eos_ids,
                reference_warmup,
            )
            warm_passed &= native_drained(warmup[0])
            for index, (service, load) in enumerate(zip(warmup[1:], rewarm_loads)):
                key = (index, load["label"])
                require(service["band"] == load["label"], "Rewarm service order changed")
                require(
                    service["request_file_sha256"] == population_hashes[load["label"]], "Frozen rewarm input changed"
                )
                signature, passed = output_signature(
                    service, populations[load["label"]], eos_ids, rewarm_references.get(key)
                )
                passed &= native_drained(service)
                if budget is None:
                    rewarm_references[key] = signature
                warm_passed &= passed
            if budget is None:
                require(
                    all(
                        r["physical_capacity"] == reference_budget
                        and r["amtb"] == "OFF"
                        and r.get("backend", "megatree") == "megatree"
                        for r in raw["loaded_worker_identity"]
                    ),
                    f"Reference must be actual native OFF{reference_budget}",
                )
                reference_identity = discovered
                reference_load_plan, reference_eos = raw["load_plan"], sorted(set(eos_ids))
                require(warm_passed, "Native warmup failed correctness or retirement")
                reference_warmup = warm_signature
            if budget is not None:
                require(
                    raw["load_plan"] == reference_load_plan and sorted(set(eos_ids)) == reference_eos,
                    "External request/arrival plan or actual EOS contract changed",
                )
                require(
                    all(
                        r["physical_capacity"] == capacity
                        and r["amtb"] == "ON"
                        and r["profile"] == lifecycle_profile
                        and r.get("backend", "megatree") == backend.name
                        for r in raw["loaded_worker_identity"]
                    ),
                    "Fixed calibration must use its actual ON physical capacity and lifecycle",
                )
                require(
                    identity is None or discovered == identity,
                    "Calibration implementation or resource identity changed",
                )
                require(
                    same_reference_implementation(reference_identity, discovered),
                    "Reference and calibration model/runtime/source contracts differ",
                )
                identity = discovered
                require(
                    identity["resource_limits"]["live_reclaim_enabled"] == live_reclaim,
                    "Calibration reclaim enable identity differs",
                )
            require(
                len(raw["services"]) == sum(load.get("phase") != "warmup" for load in loads) * repeats,
                "All planned measured services must finish",
            )
            for index, service in enumerate(raw["services"]):
                name = service.get("band")
                require(name in populations, "Service must identify its planned calibration band")
                require(
                    service["request_file_sha256"] == population_hashes[name], "Frozen calibration input bytes changed"
                )
                inputs = populations[name]
                sample_id = f"{name}/{index}/{population_hashes[name]}"
                signature, passed = output_signature(service, inputs, eos_ids, reference.get(sample_id))
                passed &= native_drained(service) and warm_passed
                if budget is None:
                    require(passed, "Native reference failed task/finish/state checks; keep the whole population")
                    reference[sample_id] = signature
                    continue
                require(sample_id in reference, "Candidate service order differs from reference")
                first = sorted(service["runtime_before_by_TP"], key=lambda r: r["rank"])
                last = sorted(service["retirement"]["both_TP_drain"], key=lambda r: r["rank"])
                histograms = [hist_delta(a, b, "decode_proposal_r_budget_histogram") for a, b in zip(first, last)]
                require(histograms[0] == histograms[1], "TP decode budget counters disagree")
                positive = {
                    int(key.split("/")[1]) for key, count in histograms[0].items() if count and int(key.split("/")[1])
                }
                actual_budget = next(iter(positive)) if len(positive) == 1 else 0
                consumed = [
                    hist_delta(a["continuous_lifecycle"], b["continuous_lifecycle"], "target_budget_histogram")
                    for a, b in zip(first, last)
                ]
                require(consumed[0] == consumed[1], "TP Target consumption counters disagree")
                # A published preference alone does not demonstrate that Target
                # consumed it. Prefill trees may legitimately retain N15 here.
                if not any(int(key.split("/")[1]) == actual_budget for key in consumed[0]):
                    actual_budget = 0
                actual_r = max((int(key.split("/")[0]) for key in histograms[0]), default=0)
                measurement = module.BudgetMeasurement(
                    name,
                    budget,
                    sample_id,
                    service["complete_hot_wall_s"],
                    sum(
                        next((i for i, token in enumerate(value[1]) if token in eos_ids), len(value[1]))
                        for value in signature.values()
                    ),
                    len(inputs),
                    len(signature),
                    bool(passed),
                    actual_r,
                    actual_budget,
                    capacity,
                )
                if name in {band.name for band in bands}:
                    samples.append(measurement)
                observations.append(
                    dict(
                        measurement=module.asdict(measurement),
                        used_for_profile=name in {band.name for band in bands},
                        scope="Complete external service condition; not an instantaneous-R reward",
                    )
                )
                if capacity == 15 and (not passed or actual_budget != budget):
                    # Preserve the failed service and its original denominator;
                    # do not launch another candidate after a failed C15 gate.
                    write(
                        args.output / "measurements.partial.json",
                        {
                            "identity": identity,
                            "storage_capacity": capacity,
                            "measurements": [module.asdict(sample) for sample in samples],
                            "all_complete_service_observations": observations,
                            "failed_service": str(job / "service" / "raw_results.json"),
                            "failed_band": name,
                        },
                    )
                    raise ValueError(
                        "C15 calibration failed complete output, retirement or actual-budget qualification"
                    )
            journal.update(
                cold_load_and_ready_s=raw["cold_load_and_ready_s"],
                warmup_complete_wall_s=warmup[0]["complete_hot_wall_s"],
                rewarm_complete_wall_s=[service["complete_hot_wall_s"] for service in warmup[1:]],
                actual_identity=discovered,
            )
            write(args.output / "collection_state.json", state)
        require(identity is not None, "No actual calibration identity collected")
        table = dict(
            identity=identity,
            backend=backend.name,
            storage_capacity=capacity,
            lifecycle_profile=lifecycle_profile,
            **({"online_policy": plan["online_policy"]} if plan.get("online_policy") is not None else {}),
            fallback_budget=plan["fallback_budget"],
            bands=[module.asdict(band) for band in bands],
            measurements=[module.asdict(sample) for sample in samples],
            all_complete_service_observations=observations,
        )
        write(args.output / "measurements.json", table)
        profile, summary = module.calibrate_profile(
            identity,
            caps,
            bands,
            samples,
            fallback_budget=plan["fallback_budget"],
            relative_tolerance=args.relative_tolerance,
            max_samples=args.max_services,
        )
        profile = reduction.with_online_policy(module, profile, plan.get("online_policy"))
        write(
            args.output / "profile.json",
            {**profile.to_dict(), "calibration_summary": summary, "calibration_pool": state["calibration_pool"]},
        )
        module.BudgetProfile.load(args.output / "profile.json", identity, caps)
        state.update(complete=True, calibration_summary=summary)
        return state
    except BaseException as error:
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state.update(
            calibration_wall_s=time.monotonic() - start,
            accelerator_chip_seconds=2 * sum(r.get("process_wall_s", 0) for r in state["runs"]),
        )
        write(args.output / "collection_state.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Explicitly load models on the caller's assigned TP2 pair")
    parser.add_argument(
        "--target-numerics",
        choices=(
            "native",
            "qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4",
            "qwen3_5_fixed64_ba16_norm16_qs1_ref_v5",
            "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6",
        ),
        default="native",
        help="Common Target numerical implementation for the reference and every calibration candidate",
    )
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--max-model-loads", type=int, default=5)
    parser.add_argument("--max-services", type=int, default=32)
    parser.add_argument("--relative-tolerance", type=float, default=0.02)
    print(json.dumps(collect(parser.parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
