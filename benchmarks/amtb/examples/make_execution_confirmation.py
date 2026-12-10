#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproduce frozen n4 inputs; no model calls or new held-set qualification."""

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

LABELS = ("B_N4_FINITE_CLOSED_C8_FULL32", "B_N4_FINITE_OPEN_STABLE_BURST_RECOVERY_FULL32")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    """Prepare exact public payloads before creating a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generate", action="store_true", help="Write to a fresh output; otherwise print the plan.")
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.absolute()
    bench = repo / "benchmarks/amtb"
    for name in ("prepare_continuous.py", "generate_columnmap.py", "examples/continuous_confirmation_c1.json"):
        if not (bench / name).is_file():
            parser.error(f"Required public source is missing: {name}")
    if output.exists() or output.is_symlink():
        parser.error("Output already exists; use a fresh directory.")
    seeds = [
        dict(measured=202912100000 + 1000 * i, warmup=202912200000 + 1000 * i, layout=7910 + i, order=8910 + i)
        for i in range(4)
    ]
    if not args.generate:
        print(
            json.dumps(
                dict(
                    units=4,
                    measured_per_unit=32,
                    warmup_per_unit=8,
                    seeds=seeds,
                    files=24,
                    model_calls=0,
                    output=str(output),
                ),
                indent=2,
            )
        )
        return
    sys.path.insert(0, str(bench))
    spec = importlib.util.spec_from_file_location("_public_frozen_n4_prepare", bench / "prepare_continuous.py")
    public = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(public)

    oracle = public.columnmap
    arrivals = json.loads((bench / "examples/continuous_confirmation_c1.json").read_text())["protocol"][
        "arrival_table_s"
    ]
    payloads, prompt_hashes, groups = {}, set(), set()
    for index, seed in enumerate(seeds):
        rows = public.make_requests(32, seed["measured"], seed["layout"], seed["order"], f"B_N4_U{index:02d}_MEASURED")
        warm = public.make_requests(
            8, seed["warmup"], seed["layout"] + 1, seed["order"] + 1, f"B_N4_U{index:02d}_WARMUP"
        )
        schedule = public.open_arrivals(rows)
        if [row["at_s"] for row in schedule] != arrivals:
            raise ValueError("Frozen absolute arrival table changed.")
        local = {
            "requests.json": rows,
            "warmup_requests.json": warm,
            "arrivals.json": schedule,
            "load_plan_full_set.json": [
                dict(label=LABELS[0], requests="requests.json", concurrency=8),
                dict(label=LABELS[1], requests="requests.json", concurrency=8, arrivals="arrivals.json"),
            ],
        }
        for name, population, count in (("oracles.json", rows, 8), ("warmup_oracles.json", warm, 2)):
            if Counter(row["source_row_count"] for row in population) != Counter(
                {4: count, 8: count, 28: count, 32: count}
            ):
                raise ValueError("Request mixture changed.")
            answers = []
            for request in population:
                prompt_hash = sha(request["text"].encode())
                if (
                    prompt_hash != request["prompt_sha256"]
                    or prompt_hash in prompt_hashes
                    or request["group"] in groups
                ):
                    raise ValueError("Duplicate or inconsistent frozen request; do not resample.")
                prompt_hashes.add(prompt_hash)
                groups.add(request["group"])
                if request["sampling"] != {"temperature": 0, "max_tokens": oracle.CAPS[request["source_row_count"]]}:
                    raise ValueError("Greedy output cap changed.")
                expected = oracle.expected_csv(request["text"])
                if expected != oracle.expected_split(request["text"]):
                    raise ValueError("Independent CSV oracles disagree.")
                answers.append(
                    dict(
                        group=request["group"],
                        prompt_sha256=prompt_hash,
                        expected_text=expected,
                        expected_sha256=sha(expected.encode()),
                        normalization="NONE",
                    )
                )
            local[name] = answers
        payloads.update({f"unit_{index:02d}/{name}": oracle.encoded(value) for name, value in local.items()})
    if len(prompt_hashes) != 160 or len(payloads) != 24:
        raise ValueError("Incomplete frozen population.")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        path = output / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    print(
        json.dumps(
            dict(
                model_calls=0,
                historical_input_reproduction=True,
                fresh_held_claim=False,
                files={name: sha(data) for name, data in payloads.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
