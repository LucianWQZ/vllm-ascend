#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare or summarize six independent continuous-service CSV sequences.

Default: describe the protocol without reading inputs or drawing requests.
Explicit --prepare uses an immutable, caller-selected contract and a fresh
directory. Commands call run_continuous.py; this tool never launches a model,
chooses devices, retries failures, selects budgets, or claims new backend support.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
import subprocess
from collections import Counter
from pathlib import Path

ROLES = ("reference", "candidate", "auto_selected_fixed", "best_native_fixed")
FULL = ("CONFIRM_CLOSED_HIGH", "CONFIRM_OPEN_STABLE_BURST_RECOVERY")
WINDOW = ("CONFIRM_WINDOW_CLOSED_HIGH_20S", "CONFIRM_WINDOW_OPEN_STABLE_BURST_RECOVERY_20S")
ARRIVALS = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    7.05,
    7.1,
    7.15,
    7.2,
    7.25,
    7.3,
    7.35,
    7.4,
    7.45,
    7.5,
    7.55,
    7.6,
    7.65,
    7.7,
    7.75,
    7.8,
    8.8,
    9.8,
    10.8,
    11.8,
    12.8,
    13.8,
    14.8,
    15.8,
)
PUBLIC_FILES = (
    "confirm_continuous.py",
    "prepare_continuous.py",
    "generate_columnmap.py",
    "run_continuous.py",
    "compare_continuous.py",
    "collect_budget_calibration.py",
    "run_columnmap.py",
    "calibrate_budgets.py",
)
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError, ImportError, subprocess.SubprocessError)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seeds(index):
    return dict(
        measured=2026121700 + 1000 * index, warmup=2026221700 + 1000 * index, layout=1907 + index, order=119 + index
    )


def protocol(unit_seeds=None):
    rows = [seeds(i) for i in range(6)] if unit_seeds is None else unit_seeds
    require(
        type(rows) is list
        and len(rows) == 6
        and all(
            type(row) is dict
            and set(row) == {"measured", "warmup", "layout", "order"}
            and all(type(value) is int and 0 <= value < 2**32 for value in row.values())
            for row in rows
        ),
        "Declare six explicit nonnegative uint32 seed rows",
    )
    require(
        len({row[key] for row in rows for key in ("measured", "warmup")}) == 12,
        "Measured and warmup seeds must be distinct across all six units",
    )
    return dict(
        units=6,
        measured_requests=32,
        independent_warmup_requests=8,
        technical_repeats=2,
        unit_seeds=[dict(row) for row in rows],
        arrival_table_s=list(ARRIVALS),
        injection_window_s=20,
        mixture_source_rows=[4, 8, 28, 32],
        primary=FULL[0],
        full_set_labels=list(FULL),
        window_labels=list(WINDOW),
        n_definition="One request/arrival sequence, after combining its two technical repetitions",
        interval="Paired log TPS ratio, Student t95, n=6, df=5, t=2.57058",
        fresh_held_claim=False,
    )


def validate_protocol(value):
    require(type(value) is dict, "Freeze the protocol before preparing requests")
    expected = protocol(value.get("unit_seeds"))
    require(value == expected, "Only predeclared seed rows may differ from the fixed measurement protocol")
    return expected


def public_modules():
    # All imports are host-only. Keeping them here also makes the default path
    # independent of the model runtime and of formal input files.
    modules = tuple(
        importlib.import_module(name) for name in ("prepare_continuous", "run_continuous", "compare_continuous")
    )
    prepare, _, compare = modules
    dependencies = (*modules, prepare.columnmap, compare.common, compare.calibration, compare.calibration.reduction)
    require(
        all(Path(module.__file__).resolve().parent == Path(__file__).resolve().parent for module in dependencies),
        "Import the source-local public benchmark helpers",
    )
    return modules


def git_snapshot(root):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True, timeout=15
        ).stdout

    changed = git("diff", "HEAD", "--name-only", "-z").split("\0")
    return dict(
        commit=git("rev-parse", "HEAD").strip(),
        tracked_dirty=git("status", "--porcelain", "--untracked-files=no").splitlines(),
        dirty_sha256={name: digest(root / name) if (root / name).is_file() else None for name in changed if name},
    )


def checked_path(base, value):
    require(isinstance(value, str) and value and not Path(value).is_absolute(), "Use relative artifact/source paths")
    return (base / value).resolve()


def validate_actions(contract, profile, backend):
    runtime, actions = contract["runtime"], contract["actions"]
    require(set(actions) == set(ROLES), "Declare exactly the four comparison roles")
    orders = contract["orders"]
    require(
        len(orders) == 2 and set(orders[0]) == set(ROLES) and len(orders[0]) == 4 and orders[1] == orders[0][::-1],
        "Two exact reversed four-role orders required",
    )
    require(not backend.experimental, "This four-arm same-backend recipe requires a native OFF backend")
    capacity = profile["capabilities"]["storage_capacity"]
    require(capacity == 48, "The current strict continuous reader validates ON with physical C48")
    limit = runtime["hard_budget_cap"]
    if limit is not None:
        backend.capabilities(capacity).plan(limit)
    resolved, aliases = {}, {}
    for role in ROLES:
        action = actions[role]
        if "same_as" in action:
            require(
                role == "best_native_fixed" and action == {"same_as": "reference"},
                "Only an explicitly identical best-native/reference action may reuse a run",
            )
            aliases[role], resolved[role] = "reference", dict(resolved["reference"])
            continue
        require(
            set(action) == {"amtb", "native_budget", "fixed_budget", "calibration_profile"},
            "Declare each actual mode, storage capacity, fixed preference and profile",
        )
        aliases[role], resolved[role] = role, dict(action)
        caps = backend.capabilities(action["native_budget"])
        caps.plan(action["native_budget"])
        require(
            limit is None or action["native_budget"] <= limit or action["amtb"] == "ON",
            "Native OFF exceeds the declared customer hard cap",
        )
        if role in ("reference", "best_native_fixed"):
            require(
                action["amtb"] == "OFF" and action["fixed_budget"] is None and action["calibration_profile"] is None,
                "Native fixed controls must remain true OFF",
            )
        else:
            require(
                action["amtb"] == "ON" and action["native_budget"] == capacity,
                "ON must retain the calibrated physical capacity",
            )
            if role == "candidate":
                require(
                    action["fixed_budget"] is None and action["calibration_profile"] == "profile.json",
                    "Full ON requires only the frozen calibration profile",
                )
            else:
                require(
                    action["calibration_profile"] is None and action["fixed_budget"] is not None,
                    "Automatic fixed needs a fixed decode preference and calibration_profile=null",
                )
                caps.plan(action["fixed_budget"])
                require(
                    action["fixed_budget"] in profile["measured_budgets"]
                    and (limit is None or action["fixed_budget"] <= limit),
                    "Automatic fixed must come from measured legal CAL candidates",
                )
    return resolved, aliases


def load_plans():
    return {
        filename: [
            dict(
                label=label,
                requests="requests.json",
                concurrency=8,
                **({"arrivals": "arrivals.json"} if "OPEN" in label else {}),
            )
            for label in labels
        ]
        for filename, labels in (("load_plan_full_set.json", FULL), ("load_plan_window20s.json", WINDOW))
    }


def populations(public, unit_seeds=None):
    """Same public generation calls/encoding as the predeclared six-unit recipe.

    Validate all 240 prompts before writing anything. A duplicate rejects the
    complete generation; there is no resampling or output-dependent selection.
    """
    oracle, seen, payloads, units = public.columnmap, set(), {}, []
    require(oracle.sha(oracle.PREFIX) == oracle.PREFIX_SHA256, "Public prefix changed")
    for index, seed in enumerate(protocol(unit_seeds)["unit_seeds"]):
        rows = public.make_requests(
            32, seed["measured"], seed["layout"], seed["order"], f"CONFIRM_U{index:02d}_MEASURED"
        )
        warm = public.make_requests(
            8, seed["warmup"], seed["layout"] + 1, seed["order"] + 1, f"CONFIRM_U{index:02d}_WARMUP"
        )
        local = {
            "requests.json": rows,
            "warmup_requests.json": warm,
            "arrivals.json": public.open_arrivals(rows),
            **load_plans(),
        }
        require(tuple(row["at_s"] for row in local["arrivals.json"]) == ARRIVALS, "Absolute arrivals changed")
        for name, population, count in (("oracles.json", rows, 8), ("warmup_oracles.json", warm, 2)):
            require(
                Counter(row["source_row_count"] for row in population)
                == Counter({4: count, 8: count, 28: count, 32: count}),
                "Business mixture changed",
            )
            answers = []
            for row in population:
                prompt = row["text"]
                require(
                    row["prompt_sha256"] == oracle.sha(prompt) and row["prompt_sha256"] not in seen,
                    "Duplicate/changed prompt: reject generation without resampling",
                )
                seen.add(row["prompt_sha256"])
                require(
                    row["sampling"] == dict(temperature=0, max_tokens=oracle.CAPS[row["source_row_count"]]),
                    "Greedy sampling/token cap changed",
                )
                text = oracle.expected_csv(prompt)
                require(text == oracle.expected_split(prompt), "Independent input-derived oracles disagree")
                answers.append(
                    dict(
                        group=row["group"],
                        prompt_sha256=row["prompt_sha256"],
                        expected_text=text,
                        expected_sha256=oracle.sha(text),
                        normalization="NONE",
                    )
                )
            local[name] = answers
        directory = f"unit_{index:02d}"
        files = {name: encoded(value) for name, value in local.items()}
        payloads.update({f"{directory}/{name}": value for name, value in files.items()})
        units.append(
            dict(
                unit=index,
                seeds=seed,
                directory=directory,
                files={name: hashlib.sha256(value).hexdigest() for name, value in files.items()},
            )
        )
    return payloads, units


def make_commands(contract, units, actions, aliases, python, runner, *, command_root=None):
    runtime, commands, entries = contract["runtime"], [], []
    customer_cap = runtime["hard_budget_cap"]
    for unit in units:
        index, directory = unit["unit"], unit["directory"]
        for batch, window in (("full_set", None), ("window20s", 20)):
            for repeat, order in enumerate(contract["orders"]):
                for role in order:
                    canonical = aliases[role]
                    job_id = f"U{index:02d}_{batch.upper()}_R{repeat}_{canonical.upper()}"
                    entries.append(dict(unit=index, batch=batch, repeat=repeat, role=role, job=job_id))
                    if role != canonical:
                        continue
                    output = f"results/{job_id}"
                    args = {
                        k: runtime[k]
                        for k in (
                            "model",
                            "draft",
                            "tree_backend",
                            "amtb_profile",
                            "max_num_seqs",
                            "context",
                            "num_gpu_blocks",
                            "hard_budget_cap",
                            "timeout",
                        )
                    }
                    args.update(
                        actions[role],
                        run=True,
                        target_only=False,
                        requests=None,
                        arrivals=None,
                        load_plan=f"{directory}/load_plan_{batch}.json",
                        output=f"{output}/service",
                        concurrency=8,
                        warmup_requests=8,
                        warmup_file=f"{directory}/warmup_requests.json",
                        repeats=1,
                        injection_window=window,
                    )
                    effective_cap = None if customer_cap is None else min(customer_cap, actions[role]["native_budget"])
                    args["hard_budget_cap"] = effective_cap
                    if command_root is not None:
                        for key in ("load_plan", "output", "warmup_file", "calibration_profile"):
                            if args[key] is not None:
                                args[key] = str((Path(command_root) / args[key]).resolve())
                    executable = runner if command_root is None else str((Path(command_root) / runner).resolve())
                    argv = [python, executable]
                    for key, value in args.items():
                        if value is None or value is False:
                            continue
                        argv.append("--" + key.replace("_", "-"))
                        if value is not True:
                            argv.append(str(value))
                    commands.append(
                        dict(
                            id=job_id,
                            unit=index,
                            batch=batch,
                            repeat=repeat,
                            role=role,
                            customer_hard_budget_cap=customer_cap,
                            effective_hard_budget_cap=effective_cap,
                            argv=argv,
                            expected_args=args,
                            directory=output,
                            raw=f"{output}/service/raw_results.json",
                            exit=f"{output}/exit.json",
                        )
                    )
    return commands, dict(schema="continuous-confirmation-index-v1", aliases=aliases, entries=entries)


def prepare(contract_path, output, python):
    output, contract_path = Path(output).resolve(), Path(contract_path).resolve()
    require(not output.exists() and not output.is_symlink(), "Fresh output directory required")
    contract = read(contract_path)
    require(contract["schema"] == "continuous-confirmation-contract-v1", "Unknown contract schema")
    frozen_protocol = validate_protocol(contract["protocol"])
    runtime = contract["runtime"]
    require(
        all(isinstance(runtime[key], str) and runtime[key].strip() for key in ("model", "draft", "tree_backend"))
        and runtime["amtb_profile"] == "continuous_v2"
        and type(runtime["num_gpu_blocks"]) is int
        and runtime["num_gpu_blocks"] > 0
        and runtime["context"] == 2048
        and runtime["max_num_seqs"] == 8
        and runtime["gpu_memory_utilization"] == 0.85
        and 20 < runtime["timeout"] < math.inf,
        "This recipe requires context2048, eight slots, memory fraction0.85 and timeout>20s",
    )
    roots = {name: checked_path(contract_path.parent, contract["sources"][name]["root"]) for name in ("ascend", "core")}
    require(
        Path(__file__).resolve().parent == roots["ascend"] / "benchmarks/amtb",
        "Run the entry from the frozen Ascend checkout",
    )
    for name, root in roots.items():
        expected = {k: contract["sources"][name][k] for k in ("commit", "tracked_dirty", "dirty_sha256")}
        require(git_snapshot(root) == expected, f"{name} source changed from the frozen contract")
    subprocess.run(
        ["git", "-C", str(roots["ascend"]), "ls-files", "--error-unmatch", "benchmarks/amtb/confirm_continuous.py"],
        check=True,
        capture_output=True,
        timeout=15,
    )
    profile_path = checked_path(contract_path.parent, contract["profile"]["path"])
    require(digest(profile_path) == contract["profile"]["sha256"], "Frozen profile bytes changed")
    profile = read(profile_path)
    public, continuous, _ = public_modules()
    calibration = continuous.backend_module()
    backend = calibration.tree_backend(runtime["tree_backend"])
    calibration.BudgetProfile.from_dict(
        profile, profile["identity"], backend.capabilities(profile["capabilities"]["storage_capacity"])
    )
    limits = profile["identity"]["resource_limits"]
    require(
        profile["identity"]["tp"] == 2
        and profile["identity"]["dtype"] == "torch.bfloat16"
        and all(
            limits[key] == runtime[arg]
            for key, arg in (
                ("max_model_len", "context"),
                ("max_num_seqs", "max_num_seqs"),
                ("num_blocks", "num_gpu_blocks"),
            )
        )
        and limits["max_tree_budget"] == (runtime["hard_budget_cap"] or profile["capabilities"]["storage_capacity"]),
        "Profile and frozen deployment resources disagree",
    )
    actions, aliases = validate_actions(contract, profile, backend)
    payloads, units = populations(public, frozen_protocol["unit_seeds"])
    bench = roots["ascend"] / "benchmarks/amtb"
    commands, index = make_commands(
        contract,
        units,
        actions,
        aliases,
        python,
        os.path.relpath(bench / "run_continuous.py", output),
        command_root=output,
    )
    payloads.update(
        {
            "profile.json": profile_path.read_bytes(),
            "contract.json": contract_path.read_bytes(),
            "commands.json": encoded(commands),
            "raw_index.json": encoded(index),
        }
    )
    manifest = dict(
        schema="continuous-confirmation-suite-v1",
        protocol=frozen_protocol,
        units=units,
        actions=actions,
        prefix_sha256=public.columnmap.PREFIX_SHA256,
        source_provenance=public.columnmap.PROVENANCE,
        sources={name: dict(root=os.path.relpath(root, output), **git_snapshot(root)) for name, root in roots.items()},
        public_files={name: digest(bench / name) for name in PUBLIC_FILES},
        files={name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()},
        unique_engine_invocations=len(commands),
        logical_arm_positions=len(index["entries"]),
    )
    payloads["manifest.json"] = encoded(manifest)
    # Complete validation precedes the first write; never overwrite an old suite.
    output.mkdir(parents=True, exist_ok=False)
    for name, value in payloads.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(value)
    return dict(
        status="PREPARED_NOT_MODEL_QUALIFIED",
        suite=str(output),
        model_calls=0,
        logical_arm_positions=len(index["entries"]),
        engine_invocations=len(commands),
    )


def check_suite(suite, *, input_files=True):
    manifest = read(suite / "manifest.json")
    require(
        manifest["schema"] == "continuous-confirmation-suite-v1",
        "Suite protocol changed",
    )
    validate_protocol(manifest["protocol"])
    for name, expected in manifest["files"].items():
        if not input_files and name.startswith("unit_"):
            continue
        require(digest(suite / name) == expected, f"Frozen suite file changed: {name}")
    require(
        manifest["protocol"] == read(suite / "contract.json")["protocol"]
        and [unit["seeds"] for unit in manifest["units"]] == manifest["protocol"]["unit_seeds"],
        "Suite seeds differ from the frozen contract or generated units",
    )
    for name, source in manifest["sources"].items():
        root = checked_path(suite, source["root"])
        require(
            git_snapshot(root) == {k: source[k] for k in ("commit", "tracked_dirty", "dirty_sha256")},
            f"{name} source changed after preparation",
        )
    bench = checked_path(suite, manifest["sources"]["ascend"]["root"]) / "benchmarks/amtb"
    for name, expected in manifest["public_files"].items():
        require(digest(bench / name) == expected, f"Public implementation changed: {name}")
    return manifest


def check_loaded_sources(arm, manifest, suite):
    for item in arm["sources"]["files"]:
        path = Path(item["path"]).resolve()
        roots = {name: checked_path(suite, source["root"]) for name, source in manifest["sources"].items()}
        matches = [name for name, root in roots.items() if path.is_relative_to(root)]
        require(len(matches) == 1, "Loaded source is outside the frozen core/Ascend trees")
        name = matches[0]
        source = manifest["sources"][name]
        require(
            item.get("git_commit") == source["commit"]
            and item.get("tracked_dirty") == source["tracked_dirty"]
            and item["sha256"] == digest(path),
            "Actual imported source differs from the frozen checkout",
        )


def load_job(job, suite, manifest, public, known):
    receipt = read(suite / job["exit"])
    require(
        receipt["argv"] == job["argv"] and receipt["returncode"] == 0,
        "Missing successful process return after native shutdown",
    )
    require(
        all(type(receipt[k]) in (int, float) and math.isfinite(receipt[k]) for k in ("started_at", "ended_at"))
        and receipt["ended_at"] > receipt["started_at"],
        "Invalid process receipt clocks",
    )
    raw_path, unit = suite / job["raw"], manifest["units"][job["unit"]]
    for name, expected in unit["files"].items():
        require(digest(suite / unit["directory"] / name) == expected, f"Frozen unit input changed: {name}")
    raw = read(raw_path)
    require(
        all(raw["args"].get(key) == value for key, value in job["expected_args"].items()),
        "Actual runner action changed",
    )
    arm = public.load_arm(raw_path, job["expected_args"]["amtb"], suite / unit["directory"], known)
    profile = read(suite / "profile.json")
    enabled, control_mode = reclaim_control(job["role"], profile)
    expected_identity = profile["identity"]
    expected_identity["resource_limits"]["max_tree_budget"] = (
        job["expected_args"]["hard_budget_cap"] or job["expected_args"]["native_budget"]
    )
    if "live_reclaim_enabled" in expected_identity["resource_limits"]:
        expected_identity["resource_limits"]["live_reclaim_enabled"] = enabled
    require(arm["identity"] == expected_identity, "Actual deployment differs from the frozen calibration identity")
    require(arm["controls"]["gpu_memory_utilization"] == 0.85, "Memory fraction changed")
    check_loaded_sources(arm, manifest, suite)
    for worker in raw["loaded_worker_identity"]:
        if "live_reclaim_enabled" in expected_identity["resource_limits"]:
            require(
                type(worker.get("live_reclaim_enabled")) is bool and "live_reclaim_control_mode" in worker,
                "Actual reclaim control fields are missing or invalid",
            )
        require(
            worker.get("live_reclaim_enabled", False) is enabled
            and worker.get("live_reclaim_control_mode", "disabled") == control_mode,
            "Actual reclaim control differs from the frozen arm role",
        )
        require(
            worker["amtb"] == job["expected_args"]["amtb"]
            and worker["profile"] == job["expected_args"]["amtb_profile"]
            and worker["H"] == 15
            and worker["pool"] == worker["child_topk"] == 64
            and worker["eager"] is True
            and worker["target_graphs"] == worker["tree_graphs"] == 0
            and worker["failed"] is False,
            "Worker execution/action contract changed",
        )
        if job["expected_args"]["amtb"] == "ON":
            require(
                worker["continuous_lifecycle"]["fixed_budget"] == job["expected_args"]["fixed_budget"],
                "Actual controller does not match the frozen fixed/profile action",
            )
    require(
        set(arm["services"]) == {(label, 0) for label in (FULL if job["batch"] == "full_set" else WINDOW)},
        "Incomplete or extra measured services",
    )
    arm["process"] = dict(receipt, wall_s=receipt["ended_at"] - receipt["started_at"])
    return arm


def reclaim_control(role, profile):
    """Full ON owns online control; fixed and native references keep it disabled."""
    require(role in ROLES, "Unknown confirmation arm")
    configured = profile["identity"]["resource_limits"].get("live_reclaim_enabled", False)
    require(type(configured) is bool, "Profile reclaim enable must be a bool")
    enabled = configured and role == "candidate"
    return enabled, "auto" if enabled else "disabled"


def paired_services(left, right, batch, public):
    def scope(arm):
        identity = arm["identity"]
        return (
            {k: v for k, v in identity.items() if k != "resource_limits"},
            {
                k: v
                for k, v in identity["resource_limits"].items()
                if k not in ("max_tree_budget", "live_reclaim_enabled")
            },
            arm["controls"],
            {k: v for k, v in arm["sources"].items() if k != "files"},
            sorted(item["sha256"] for item in arm["sources"]["files"]),
        )

    require(scope(left) == scope(right), "Paired runtime/source/external resource contract changed")
    require(
        left["eos"] == right["eos"]
        and left["warm_signature"] == right["warm_signature"]
        and left["services"].keys() == right["services"].keys(),
        "Warmup/EOS/service pairing changed",
    )
    pairs = []
    for key, (ls, lm, li) in left["services"].items():
        rs, rm, ri = right["services"][key]
        lp, rp = left["plans"][key[0]][0], right["plans"][key[0]][0]
        require(
            ls["label"] == rs["label"]
            and all(lp[k] == rp[k] for k in ("request_file_sha256", "arrival_file_sha256", "arrivals", "concurrency")),
            "Offered work changed",
        )
        window, equal = batch == "window20s", li == ri
        require(window or equal, "Full-set inputs/output IDs/text/EOS/finish/stop differ")
        pairs.append(
            dict(
                band=key[0],
                arrival_mode=ls["mode"],
                equal_accepted_work=equal,
                primary_eligible=not window and key[0] == FULL[0] and equal,
                accepted_groups={
                    "reference": [r["group"] for r in ls["requests"]],
                    "candidate": [r["group"] for r in rs["requests"]],
                },
                reference=lm,
                candidate=rm,
                effect=public.effect(lm, rm) if not window and equal else None,
            )
        )
    return pairs


def combine_repetitions(pairs):
    primary = [pair for pair in pairs if pair["primary_eligible"]]
    require(len(primary) == 2, "Exactly two complete closed-high technical repetitions required")
    totals = {
        role: {
            key: sum(pair[role][key] for pair in primary)
            for key in ("output_tokens", "complete_hot_wall_s", "request_count")
        }
        for role in ("reference", "candidate")
    }
    for values in totals.values():
        require(values["complete_hot_wall_s"] > 0 and values["output_tokens"] > 0, "Positive complete work required")
        values["token_per_s"] = values["output_tokens"] / values["complete_hot_wall_s"]
    require(totals["reference"]["output_tokens"] == totals["candidate"]["output_tokens"], "Unequal primary work")
    return dict(**totals, ratio=totals["candidate"]["token_per_s"] / totals["reference"]["token_per_s"])


def summarize_units(units):
    valid = [unit for unit in units if unit.get("primary") is not None]
    report = dict(
        planned_n=6,
        valid_n=len(valid),
        unit_results=units,
        complete=len(valid) == len(units) == 6,
        geometric_tps_ratio=None,
        paired_log_ratio_t95=None,
        pooled_tps_ratio=None,
    )
    if not report["complete"]:
        return report  # Failed/missing units cannot silently become a smaller confirmation.
    values = [math.log(unit["primary"]["ratio"]) for unit in units]
    center = statistics.mean(values)
    half = 2.57058 * statistics.stdev(values) / math.sqrt(6)
    totals = {
        role: {
            key: sum(unit["primary"][role][key] for unit in units) for key in ("output_tokens", "complete_hot_wall_s")
        }
        for role in ("reference", "candidate")
    }
    report.update(
        geometric_tps_ratio=math.exp(center),
        paired_log_ratio_t95=dict(n=6, df=5, t=2.57058, lower=math.exp(center - half), upper=math.exp(center + half)),
        pooled_tps_ratio=(totals["candidate"]["output_tokens"] / totals["candidate"]["complete_hot_wall_s"])
        / (totals["reference"]["output_tokens"] / totals["reference"]["complete_hot_wall_s"]),
    )
    return report


def aggregate(suite):
    # Retain all six units even when the suite-level contract itself is invalid.
    errors = []
    try:
        manifest = check_suite(suite, input_files=False)
        _, _, public = public_modules()
    except ERRORS as error:
        return dict(
            schema="continuous-confirmation-summary-v1",
            protocol=protocol(),
            qualified=False,
            errors=[str(error)],
            units=[dict(unit=i, errors=[str(error)]) for i in range(6)],
            comparisons={},
        )
    commands, index = read(suite / "commands.json"), read(suite / "raw_index.json")
    by_id = {job["id"]: job for job in commands}
    require(len(by_id) == len(commands), "Duplicate command IDs")
    entries = {(row["unit"], row["batch"], row["repeat"], row["role"]): row["job"] for row in index["entries"]}
    comparisons = {role: [] for role in ("reference", "auto_selected_fixed", "best_native_fixed")}
    previous_end, order_errors = None, {}
    for job in commands:
        try:
            receipt = read(suite / job["exit"])
            require(
                previous_end is None or receipt["started_at"] >= previous_end,
                "Frozen serial/reversed execution order changed",
            )
            previous_end = receipt["ended_at"]
        except ERRORS as error:
            order_errors[job["id"]] = str(error)
    for unit in range(6):
        results = {role: dict(unit=unit, errors=[], pairs=[], raw=[], primary=None) for role in comparisons}
        known = {}
        for batch in ("full_set", "window20s"):
            for repeat in range(2):
                loaded, failures, cache = {}, {}, {}
                for role in ROLES:
                    job_id = entries.get((unit, batch, repeat, role))
                    try:
                        require(job_id in by_id, "Missing unit/action/repetition in raw index")
                        job = by_id[job_id]
                        require(
                            job["unit"] == unit and job["batch"] == batch and job["repeat"] == repeat,
                            "Raw index joined a different service",
                        )
                        require(job_id not in order_errors, order_errors.get(job_id, ""))
                        if job_id not in cache:
                            cache[job_id] = load_job(job, suite, manifest, public, known)
                        loaded[role] = cache[job_id]
                    except ERRORS as error:
                        failures[role] = str(error)
                for role, result in results.items():
                    try:
                        require(
                            role not in failures and "candidate" not in failures, json.dumps(failures, sort_keys=True)
                        )
                        pairs = paired_services(loaded[role], loaded["candidate"], batch, public)
                        result["pairs"].extend(dict(pair, batch=batch, technical_repeat=repeat) for pair in pairs)
                        result["raw"].append(
                            dict(
                                batch=batch,
                                technical_repeat=repeat,
                                actual_modes=[
                                    by_id[entries[(unit, batch, repeat, r)]]["expected_args"]["amtb"]
                                    for r in (role, "candidate")
                                ],
                                shared_actual_reference=index["aliases"][role]
                                if index["aliases"][role] != role
                                else None,
                                arms={
                                    r: {
                                        k: loaded[r][k]
                                        for k in (
                                            "path",
                                            "sha256",
                                            "native_capacity",
                                            "action_configuration",
                                            "cold_load_and_ready_s",
                                            "warmup",
                                            "process",
                                        )
                                    }
                                    for r in (role, "candidate")
                                },
                            )
                        )
                    except ERRORS as error:
                        result["errors"].append(dict(batch=batch, technical_repeat=repeat, error=str(error)))
        for role, result in results.items():
            try:
                require(not any(error["batch"] == "full_set" for error in result["errors"]), "A full-set pair failed")
                result["primary"] = combine_repetitions(result["pairs"])
            except ERRORS as error:
                result["errors"].append(dict(batch="primary", error=str(error)))
            comparisons[role].append(result)
    summaries = {
        role: dict(
            summarize_units(units),
            interpretation="primary fullON/native-default"
            if role == "reference"
            else "descriptive fullON/auxiliary; shares the fullON observations with primary",
        )
        for role, units in comparisons.items()
    }
    return dict(
        schema="continuous-confirmation-summary-v1",
        protocol=manifest["protocol"],
        comparisons=summaries,
        errors=errors,
        qualified=all(not unit["errors"] for units in comparisons.values() for unit in units),
        performance_claim_scope="Experimental CSV only; no deployment/backend qualification inferred",
        timing_note=(
            "Hot wall includes accepted-set native/device drain. Cold constructor, warmup and process wall "
            "are separate; calibration cost is not measured here."
        ),
        open_window_note=(
            "Open wall includes arrival gaps. Window accepted sets may differ and never enter primary "
            "totals; chunk metrics are not token ITL."
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--aggregate", action="store_true")
    mode.add_argument(
        "--check", action="store_true", help="Check immutable suite/source bytes without drawing requests"
    )
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--python", default="python3", help="Qualified model-environment interpreter for emitted commands"
    )
    args = parser.parse_args(argv)
    if not (args.prepare or args.aggregate or args.check):
        print(
            json.dumps(
                dict(status="DRY_PROTOCOL_ONLY", model_calls=0, files_read=0, protocol=protocol()), sort_keys=True
            )
        )
        return 0
    if args.prepare:
        require(
            args.contract is not None and args.output is not None and args.suite is None,
            "Use --prepare --contract --output FRESH_DIRECTORY",
        )
        result = prepare(args.contract, args.output, args.python)
    else:
        require(args.suite is not None and args.contract is None, "Use --suite for check/aggregate")
        if args.check:
            check_suite(args.suite.resolve())
            result = dict(status="IMMUTABLE_SUITE_CHECKED", model_calls=0)
        else:
            require(
                args.output is not None and not args.output.exists() and not args.output.is_symlink(),
                "Fresh aggregate output required",
            )
            result = aggregate(args.suite.resolve())
            with args.output.open("xb") as handle:
                handle.write(encoded(result))
            print(json.dumps(dict(output=str(args.output), qualified=result["qualified"])))
            return 0 if result["qualified"] else 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
