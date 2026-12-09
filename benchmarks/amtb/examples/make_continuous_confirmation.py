#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the historical C1 input/order template to explicit deployment assets.

Writes a fresh contract only. The existing confirm_continuous.py owns input
preparation, validation and aggregation; this helper never launches a model.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_reference(profile, limit):
    """One fixed action from complete recorded calibration-band costs."""
    report = profile.get("calibration_summary", {})
    require(report.get("selection_basis") == "complete-service-calibration", "Complete calibration required")
    tolerance = report.get("relative_tolerance")
    require(
        type(tolerance) in (int, float) and math.isfinite(tolerance) and 0 <= tolerance < 1,
        "Invalid recorded calibration tolerance",
    )
    bands = report.get("bands")
    require(isinstance(bands, dict) and bands, "Missing retained calibration bands")
    rates = {}
    for budget in profile["measured_budgets"]:
        if budget > limit:
            continue
        observations = [band.get("candidates", {}).get(str(budget), {}) for band in bands.values()]
        eligible = all(
            all(
                row.get(key) is True
                for key in ("correctness_passed", "same_work", "actual_budget_matches", "actual_max_rows_in_band")
            )
            and all(
                type(row.get(key)) in (int, float) and math.isfinite(row[key]) and row[key] > 0
                for key in ("output_tokens", "wall_seconds")
            )
            for row in observations
        )
        if eligible:
            rates[budget] = sum(row["output_tokens"] for row in observations) / sum(
                row["wall_seconds"] for row in observations
            )
    require(bool(rates), "No qualified common fixed calibration candidate")
    best = max(rates.values())
    return min(budget for budget, rate in rates.items() if rate >= best * (1 - tolerance))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ascend-source", "core-source", "model", "draft", "profile", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--python", required=True, help="Qualified model interpreter or launcher; symlink preserved")
    parser.add_argument("--native-default-budget", type=int, required=True, help="Actual customer's native OFF setting")
    parser.add_argument(
        "--best-native-budget", type=int, required=True, help="True-native fixed budget selected on DEV"
    )
    args = parser.parse_args()
    roots = {name: getattr(args, name + "_source").resolve() for name in ("ascend", "core")}
    bench = roots["ascend"] / "benchmarks/amtb"
    require((bench / "confirm_continuous.py").is_file(), "Ascend source lacks confirmation entry")
    require((roots["core"] / "vllm/v1/engine/core.py").is_file(), "Core source is not a vLLM checkout")
    for model in (args.model, args.draft):
        require(model.is_dir() and (model / "config.json").is_file(), "Use existing local model/config assets")
    python = shutil.which(args.python)
    require(python is not None, "Model interpreter/launcher is missing or not executable")
    python = os.path.abspath(python)  # resolve() would silently remove a virtualenv interpreter symlink.
    output = Path(os.path.abspath(args.output))
    require(not output.exists() and not output.is_symlink(), "Fresh contract output required")
    require(args.profile.is_file(), "Profile path does not exist")
    profile = json.loads(args.profile.read_text())
    sys.path.insert(0, str(bench))
    public = importlib.import_module("confirm_continuous")
    require(Path(public.__file__).resolve() == bench / "confirm_continuous.py", "Wrong confirmation module")
    _, continuous, _ = public.public_modules()
    module = continuous.backend_module()
    capacity = profile["capabilities"]["storage_capacity"]
    backend = module.tree_backend("megatree")
    module.BudgetProfile.from_dict(profile, profile["identity"], backend.capabilities(capacity))
    limits = profile["identity"]["resource_limits"]
    require(
        limits["max_model_len"] == 2048
        and limits["max_num_seqs"] == 8
        and profile["identity"]["tp"] == 2
        and profile["identity"]["dtype"] == "torch.bfloat16"
        and capacity == 48
        and type(limits.get("num_blocks")) is int
        and limits["num_blocks"] > 0,
        "C1 requires a qualified context2048/cap8/C48/BF16/TP2 profile with actual native pool",
    )
    cap = limits["max_tree_budget"]
    for budget in (args.native_default_budget, args.best_native_budget):
        backend.capabilities(budget).plan(budget)
        require(budget <= cap, "Native setting exceeds the profile's explicit customer hard cap")
    snapshots = {name: public.git_snapshot(root) for name, root in roots.items()}
    require(all(not snap["tracked_dirty"] for snap in snapshots.values()), "Use clean source checkouts")
    template = Path(__file__).with_name("continuous_confirmation_c1.json")
    contract = json.loads(template.read_text())
    public.validate_protocol(contract["protocol"])
    runtime = contract["runtime"]
    runtime.update(
        model=os.path.abspath(args.model),
        draft=os.path.abspath(args.draft),
        max_num_seqs=limits["max_num_seqs"],
        context=limits["max_model_len"],
        num_gpu_blocks=limits["num_blocks"],
        hard_budget_cap=cap,
    )
    contract["sources"] = {
        name: dict(root=os.path.relpath(root, output.parent), **snapshots[name]) for name, root in roots.items()
    }
    contract["profile"] = {
        "path": os.path.relpath(args.profile.resolve(), output.parent),
        "sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
    }
    actions = contract["actions"]
    actions["reference"]["native_budget"] = args.native_default_budget
    actions["best_native_fixed"]["native_budget"] = args.best_native_budget
    for role in ("candidate", "auto_selected_fixed"):
        actions[role]["native_budget"] = capacity
    actions["auto_selected_fixed"]["fixed_budget"] = fixed_reference(profile, cap)
    public.validate_actions(contract, profile, backend)
    payload = public.encoded(contract)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(payload)
    prepare = [
        sys.executable,
        str(bench / "confirm_continuous.py"),
        "--prepare",
        "--contract",
        str(output),
        "--output",
        str(output.with_suffix("")) + "-suite",
        "--python",
        python,
    ]
    print(
        json.dumps(
            dict(
                contract=str(output),
                contract_sha256=hashlib.sha256(payload).hexdigest(),
                model_calls=0,
                automatic_fixed_budget=actions["auto_selected_fixed"]["fixed_budget"],
                prepare_argv=prepare,
                note="C1 semantic inputs/order with newly bound deployment assets; original frozen argv differs. "
                "Workers still validate configured model, environment, hardware and profile identity before ready.",
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
