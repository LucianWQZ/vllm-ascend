#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce retained production measurements into a deployment budget profile.

This command does not load a model, fabricate measurements, or establish NPU
qualification. The service benchmark owns collection, its time/call budget,
strict output/state checks, and independent confirmation of the chosen table.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def calibration_module():
    # Loading this pure host module must not initialize the NPU plugin.
    path = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2/spec_decode/tree/calibration_profile.py"
    spec = importlib.util.spec_from_file_location("_amtb_calibration_profile", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements", type=Path, required=True, help="JSON identity, capacity, bands and measurements"
    )
    parser.add_argument("--output", type=Path, required=True, help="New profile JSON; existing files are preserved")
    parser.add_argument("--relative-tolerance", type=float, default=0.02)
    parser.add_argument("--max-samples", type=int, default=48)
    args = parser.parse_args()
    module = calibration_module()
    data = json.loads(args.measurements.read_text())
    profile, report = module.calibrate_profile(
        data["identity"],
        module.tree_backend(data.get("backend", "megatree")).capabilities(data["storage_capacity"]),
        [module.LoadBand(**row) for row in data["bands"]],
        [module.BudgetMeasurement(**row) for row in data["measurements"]],
        fallback_budget=data["fallback_budget"],
        relative_tolerance=args.relative_tolerance,
        max_samples=args.max_samples,
    )
    output = profile.to_dict()
    output["calibration_summary"] = report
    # An explicit new file prevents silently changing an already frozen table.
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    # This also exercises the same identity check used at deployment startup.
    module.BudgetProfile.load(args.output, data["identity"], profile.capabilities)
    print(json.dumps({"profile": str(args.output), **report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
