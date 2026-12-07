#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare public continuous DEV/demo CSV tasks; dry by default, never loads models.

Use --generate for a fresh output directory. Model and draft identities are
explicit caller inputs for the collector plans, not downloaded or inspected.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import generate_columnmap as columnmap

PRESET_COUNTS = {"smoke": 16, "measure": 64}
WARMUP_COUNT = 8
ARRIVAL_INTERVALS = {"stable": 1.0, "burst": 0.05, "recovery": 1.0}


def make_requests(count, seed, layout_seed, order_seed, prefix):
    rows, _, _, _ = columnmap.make_population(count // 8, seed, layout_seed)
    for index, row in enumerate(rows):
        row["group"] = f"{prefix}_TASK_{index:04d}"
        row["batch"] = f"{prefix}_SOURCE_COHORT_{index // 8:03d}"
    # The source generator's finite8 cohorts are flattened before any output.
    random.Random(order_seed).shuffle(rows)
    return rows


def open_arrivals(rows):
    """External illustrative load, frozen without observing any completion."""
    quarter, at_s, result = len(rows) // 4, 0.0, []
    for index, row in enumerate(rows):
        phase = "stable" if index < quarter else "burst" if index < 3 * quarter else "recovery"
        if index:
            at_s += ARRIVAL_INTERVALS[phase]
        result.append({"group": row["group"], "at_s": round(at_s, 9), "phase": phase})
    return result


def prepare(args):
    count = PRESET_COUNTS[args.preset]
    columnmap.require(
        all(type(s) is int and s >= 0 for s in (args.seed, args.warmup_seed, args.layout_seed, args.order_seed)),
        "Nonnegative independent seeds required",
    )
    columnmap.require(
        set(range(args.seed, args.seed + count)).isdisjoint(range(args.warmup_seed, args.warmup_seed + WARMUP_COUNT)),
        "Measured and warmup request seed ranges must be disjoint",
    )
    rows = make_requests(count, args.seed, args.layout_seed, args.order_seed, "DEV_MEASURED")
    warm = make_requests(WARMUP_COUNT, args.warmup_seed, args.layout_seed + 1, args.order_seed + 1, "DEV_WARMUP")
    columnmap.require(
        len({r["prompt_sha256"] for r in rows + warm}) == count + WARMUP_COUNT,
        "Duplicate tasks: reject the whole population without resampling",
    )
    payloads = {
        "requests.json": rows,
        "warmup_requests.json": warm,
        "arrivals.json": open_arrivals(rows),
    }
    for capacity in (4, 8):
        for mode in ("closed", "open"):
            payloads[f"load_plan_{mode}_m{capacity}.json"] = [
                {
                    "label": f"DEV_{mode}_m{capacity}",
                    "requests": "requests.json",
                    "concurrency": capacity,
                    **({"arrivals": "arrivals.json"} if mode == "open" else {}),
                }
            ]
        loads = []
        for name, lower, upper in (("low", 1, 1), ("mid", 2, capacity // 2), ("high", capacity // 2 + 1, capacity)):
            loads.append(
                {
                    "band": {"name": name, "min_rows": lower, "max_rows": upper, "max_context": 2048},
                    "requests": "requests.json",
                    "concurrency": upper,
                }
            )
        payloads[f"calibration_plan_m{capacity}.json"] = {
            "model": args.model,
            "draft": args.draft,
            "context": 2048,
            "max_num_seqs": capacity,
            "budgets": [15, 24, 32, 48],
            "fallback_budget": 15,
            "repeats": 1,
            "warmup_requests": WARMUP_COUNT,
            "service_timeout": 600,
            "loads": loads,
            "qualification": "DEV_DEMO_ONLY_NOT_HELD",
            "warmup_note": "Collector reuses first 8 measured tasks; separate warmup file is for direct runner only.",
        }
    encoded = {name: columnmap.encoded(value) for name, value in payloads.items()}
    metadata = {
        "schema": "public-continuous-columnmap-dev-v1",
        "qualification": "DEV_DEMO_ONLY_TOKENIZATION_AND_MODEL_QUALIFICATION_PENDING",
        "fresh_HELD_claim": False,
        "preset": args.preset,
        "model_calls": 0,
        "request_filtering": False,
        "output_length_screening": False,
        "resampling": False,
        "seed": args.seed,
        "warmup_seed": args.warmup_seed,
        "layout_seed": args.layout_seed,
        "order_seed": args.order_seed,
        "warmup_layout_seed": args.layout_seed + 1,
        "warmup_order_seed": args.order_seed + 1,
        "measured_requests": count,
        "independent_warmup_requests": WARMUP_COUNT,
        "rows_by_count": dict(sorted(Counter(r["source_row_count"] for r in rows).items())),
        "warmup_rows_by_count": dict(sorted(Counter(r["source_row_count"] for r in warm).items())),
        "ordered_prompt_hashes_sha256": columnmap.sha("\n".join(r["prompt_sha256"] for r in rows)),
        "warmup_ordered_prompt_hashes_sha256": columnmap.sha("\n".join(r["prompt_sha256"] for r in warm)),
        "prefix_sha256": columnmap.PREFIX_SHA256,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_generator_sha256": hashlib.sha256(Path(columnmap.__file__).read_bytes()).hexdigest(),
        "arrival_intervals_s": ARRIVAL_INTERVALS,
        "arrival_note": "Fixed illustrative stable/burst/recovery schedule, not tuned from observed outputs.",
        "resource_conditions": "Same backend and context2048 with max_num_seqs4/8; no cross-backend claim.",
        "direct_warmup_note": "Pass warmup_requests.json via --warmup-file --warmup-requests 8.",
        "collector_warmup_note": "Collector has no warmup-file option; reuses first 8 measured tasks.",
        "files": {name: hashlib.sha256(value).hexdigest() for name, value in encoded.items()},
    }
    encoded["metadata.json"] = columnmap.encoded(metadata)
    return encoded, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Write CPU-only artifacts to a fresh directory")
    parser.add_argument("--preset", choices=tuple(PRESET_COUNTS), default="smoke")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--warmup-seed", type=int, default=20262207)
    parser.add_argument("--layout-seed", type=int, default=907)
    parser.add_argument("--order-seed", type=int, default=19)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    columnmap.require(bool(args.model.strip()) and bool(args.draft.strip()), "Explicit model and draft required")
    columnmap.require(not args.output.exists() and not args.output.is_symlink(), "Fresh --output directory required")
    payloads, metadata = prepare(args)
    if args.generate:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in payloads.items():
            with (args.output / name).open("xb") as handle:
                handle.write(value)
    print(
        json.dumps(
            {
                "status": "GENERATED_DEV_DEMO" if args.generate else "DRY_DEV_DEMO_PLAN_ONLY",
                "measured_requests": metadata["measured_requests"],
                "independent_warmup_requests": WARMUP_COUNT,
                "files_created": len(payloads) if args.generate else 0,
                "model_calls": 0,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
