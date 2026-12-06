#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Public finite8 CSV-to-pipe data. Default dry; uses the repository regex dependency.

Workload and provenance are in docs/source/features/adaptive_tree_budgets.md. No historical
request, output, experiment path, model import, or tokenizer is required.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import platform
import random
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import regex as re

SCENE = "business_columnmap8_mixed4short4long_v1"
ROW_COUNTS = (4, 8, 28, 32)
CAPS = {4: 256, 8: 256, 28: 1024, 32: 1024}
CITIES = (
    "London",
    "Paris",
    "Berlin",
    "Madrid",
    "Dublin",
    "Boston",
    "Austin",
    "Seattle",
    "Denver",
    "Miami",
    "Tokyo",
    "Osaka",
    "Sydney",
    "Perth",
    "Rome",
    "Milan",
    "Oslo",
    "Lima",
    "Doha",
    "Riga",
)
TIERS = ("Basic", "Plus", "Pro", "Elite")
ACTIONS = ("Create", "Renew", "Pause", "Close", "Review", "Ship", "Return", "Cancel")
DELIMITER = "\nInput CSV:\nrow_id,city,tier,action\n"
PREFIX = (
    "Convert CSV records into a pipe-separated operations export. "
    "Copy every field exactly, preserving row order and case.\n"
    "Output only these four columns in this order: action|tier|city|row_id\n"
    "Every output data row must contain exactly three literal | separators and zero commas.\n"
    "Use one LF between rows. No final LF, spaces, quotes, code fences, explanations, sorting or extra fields.\n"
    "\nWorked example using unrelated records:\n"
    "Input:\nrow_id,city,tier,action\nDEMO1,Oslo,Demo,Send\nDEMO2,Rome,Trial,Hold\n"
    "Output:\naction|tier|city|row_id\nSend|Demo|Oslo|DEMO1\nHold|Trial|Rome|DEMO2\n"
    "\nNow transform only the following input. Do not include the example in your output.\n"
    "Input CSV:\nrow_id,city,tier,action\n"
)
PREFIX_SHA256 = "f51ddd6a10cb1ea840699cd8e245b06c956acb3cd1f1cd0b7f82ee7a6597f130"
PROVENANCE = {
    "materializer": "prepare_frozen_mixed4short4long_v2.py::materialize",
    "materializer_sha256": "e22dbfaddb71e465a80b5dd003d01cfe378c4305e68444f3baee56eddc7ca696",
    "rules_sha256": "2623156dfcfd505711860e38586a4c2018886257e06c84ad6d61d23d77db824a",
    "csv_oracle": "generate_frozen_columnmap_v1.py::independent_expected",
    "csv_oracle_source_sha256": "fcfec0d27769b40a059804ece326bbeea73912f756e432a03921721fb393fe01",
    "split_oracle": "grade_cal_request.py::derive",
    "split_oracle_source_sha256": "e52df4af8250a8b7739d0a9c9cf22a11e4932816b2b7bac700bd6fba0ab62523",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("ascii")


def expected_csv(prompt):
    """Oracle one: a strict CSV parser, independent of generated tuples."""
    require(
        type(prompt) is str and prompt.isascii() and prompt.startswith(PREFIX) and prompt.count(DELIMITER) == 1,
        "One unchanged public CSV prompt required",
    )
    payload = prompt.split(DELIMITER)[1]
    records = list(csv.DictReader(io.StringIO("row_id,city,tier,action\n" + payload), strict=True))
    require(2 <= len(records) <= 32, "CSV row count outside the business task")
    require(
        all(set(row) == {"row_id", "city", "tier", "action"} for row in records), "Exactly four CSV fields required"
    )
    require(
        all(type(v) is str and re.fullmatch("[A-Za-z0-9]+", v) for row in records for v in row.values()),
        "Nonempty ASCII alphanumeric fields required",
    )
    require(len({row["row_id"] for row in records}) == len(records), "Duplicate input row ID")
    return "action|tier|city|row_id\n" + "\n".join(
        "|".join(row[key] for key in ("action", "tier", "city", "row_id")) for row in records
    )


def expected_split(prompt):
    """Oracle two: delimiter splitting and index permutation; no CSV parser."""
    require(
        type(prompt) is str and prompt.isascii() and prompt.startswith(PREFIX) and prompt.count(DELIMITER) == 1,
        "One unchanged public CSV prompt required",
    )
    lines = prompt.split(DELIMITER)[1].split("\n")
    require(2 <= len(lines) <= 32, "Input row count outside the business task")
    result, seen = ["action|tier|city|row_id"], set()
    for line in lines:
        fields = line.split(",")
        require(
            len(fields) == 4 and all(re.fullmatch("[A-Za-z0-9]+", x) for x in fields),
            "Exactly four nonempty unquoted fields required",
        )
        require(fields[0] not in seen, "Duplicate input row ID")
        seen.add(fields[0])
        result.append("|".join(fields[index] for index in (3, 2, 1, 0)))
    return "\n".join(result)


def grade(prompt, actual):
    require(type(actual) is str, "Output text must be a string")
    wanted = expected_csv(prompt)
    require(wanted == expected_split(prompt), "Independent input Oracles disagree")
    return {
        "passed": actual.encode("utf8") == wanted.encode("ascii"),
        "expected_sha256": sha(wanted),
        "actual_sha256": hashlib.sha256(actual.encode("utf8")).hexdigest(),
        "normalization": "NONE",
    }


def layout(cohorts, seed):
    require(type(cohorts) is int and 1 <= cohorts <= 128, "Use 1..128 complete finite8 cohorts")
    require(type(seed) is int and seed >= 0, "Explicit nonnegative layout seed required")
    rng, result = random.Random(seed), []
    while len(result) < cohorts:
        base, offsets = [0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 2, 3]
        rng.shuffle(base)
        rng.shuffle(offsets)
        result.extend([[ROW_COUNTS[(x + offset) % 4] for x in base] for offset in offsets])
    return result[:cohorts]


def make_population(cohorts, seed, layout_seed, *, frozen_layout=None):
    require(type(seed) is int and seed >= 0, "Explicit nonnegative request seed required")
    require(sha(PREFIX) == PREFIX_SHA256, "Original worked-example prefix changed")
    counts = layout(cohorts, layout_seed) if frozen_layout is None else frozen_layout["rows_by_cohort"]
    if frozen_layout is not None:
        require(
            frozen_layout["schema"] == "public-v36-held48-layout-v1"
            and frozen_layout["prefix_sha256"] == PREFIX_SHA256
            and cohorts == 6
            and frozen_layout["ordered_prompt_hashes_sha256"]
            == "602026bf95a64b15b9ab3405021154969dc010af0e25910bd731467173a5a51a"
            and len(counts) == 6
            and len(frozen_layout["request_seeds_by_cohort"]) == 6,
            "Exact public historical48 layout required; this is not a new HELD population",
        )
        require(
            all(len(r) == len(s) == 8 for r, s in zip(counts, frozen_layout["request_seeds_by_cohort"])),
            "All six complete finite8 layouts and seed vectors are required",
        )
        require(
            all(type(x) is int and x >= 0 for s in frozen_layout["request_seeds_by_cohort"] for x in s)
            and len({x for s in frozen_layout["request_seeds_by_cohort"] for x in s}) == 48,
            "Exact unique nonnegative request seeds required",
        )
    require(
        all(Counter(c) == Counter({4: 2, 8: 2, 28: 2, 32: 2}) for c in counts),
        "Every complete cohort must retain the business multiset",
    )
    requests, oracles, batches, seen = [], [], [], set()
    for cohort, row_counts in enumerate(counts):
        batch = f"PUBLIC_COLUMNMAP_B{cohort:03d}"
        groups = []
        for position, count in enumerate(row_counts):
            request_seed = (
                seed + 8 * cohort + position
                if frozen_layout is None
                else frozen_layout["request_seeds_by_cohort"][cohort][position]
            )
            rng, items = random.Random(request_seed), []
            for _ in range(count):
                city = rng.choice(CITIES)
                tier = rng.choice(TIERS)
                action = rng.choice(ACTIONS)
                row_id = format(rng.getrandbits(48), "012x")
                require(row_id not in seen, "Duplicate catalog ID: reject population without resampling")
                seen.add(row_id)
                items.append((row_id, city, tier, action))
            prompt = PREFIX + "\n".join(",".join(item) for item in items)
            tuple_expected = "action|tier|city|row_id\n" + "\n".join(
                "|".join(item[i] for i in (3, 2, 1, 0)) for item in items
            )
            require(
                expected_csv(prompt) == expected_split(prompt) == tuple_expected,
                "Both input-derived Oracles must match the complete tuple construction",
            )
            group = f"{batch}_P{position}"
            groups.append(group)
            requests.append(
                dict(
                    group=group,
                    batch=batch,
                    position=position,
                    seed=request_seed,
                    amtb_scene=SCENE,
                    scenario=SCENE,
                    source_row_count=count,
                    kind="short_task" if count in (4, 8) else "long_task",
                    inference_template_family="ascii_routing_column_permutation_v1",
                    prompt_version="ascii_routing_pipe_example_proposal_v1",
                    text=prompt,
                    prompt_sha256=sha(prompt),
                    sampling=dict(temperature=0, max_tokens=CAPS[count]),
                )
            )
            oracles.append(
                dict(
                    group=group,
                    prompt_sha256=sha(prompt),
                    expected_text=tuple_expected,
                    expected_sha256=sha(tuple_expected),
                    normalization="NONE",
                )
            )
        batches.append(dict(id=batch, groups=groups))
    require(
        all(Counter(c) == Counter({4: 2, 8: 2, 28: 2, 32: 2}) for c in counts),
        "Each cohort must retain the complete four-short/four-long population",
    )
    if frozen_layout is not None:
        require(
            sha("\n".join(r["prompt_sha256"] for r in requests)) == frozen_layout["ordered_prompt_hashes_sha256"],
            "Historical prompt bytes differ; reject the whole reproduction without retry",
        )
    return requests, batches, oracles, counts


def validate_service_size(size, cohorts):
    require(
        size is None or (type(size) is int and size > 0 and cohorts % size == 0),
        "--cohorts-per-service must be a positive integer dividing the cohort count",
    )


def service_payloads(requests, batches, oracles, size):
    validate_service_size(size, len(batches))
    require(size is not None, "A service size is required for slicing")
    ordered_groups = [group for batch in batches for group in batch["groups"]]
    require(
        len(ordered_groups) == len(set(ordered_groups))
        and ordered_groups == [row["group"] for row in requests] == [row["group"] for row in oracles],
        "Services require exact ordered request/batch/Oracle ownership",
    )
    payloads = {}
    for index, start in enumerate(range(0, len(batches), size)):
        selected_batches = batches[start : start + size]
        groups = {group for batch in selected_batches for group in batch["groups"]}
        selected = {
            "requests.json": [row for row in requests if row["group"] in groups],
            "batches.json": selected_batches,
            "oracles.json": [row for row in oracles if row["group"] in groups],
        }
        payloads.update({f"S{index:02d}/{name}": encoded(rows) for name, rows in selected.items()})
    return payloads


def write_population(args):
    frozen = None
    if args.mode == "reproduce-v36-held48":
        frozen = json.loads(Path(args.layout or Path(__file__).with_name("v36_held48_layout.json")).read_text())
    cohorts = 6 if frozen else args.cohorts
    service_size = getattr(args, "cohorts_per_service", None)
    validate_service_size(service_size, cohorts)
    requests, batches, oracles, counts = make_population(cohorts, args.seed, args.layout_seed, frozen_layout=frozen)
    payloads = {"requests.json": encoded(requests), "batches.json": encoded(batches), "oracles.json": encoded(oracles)}
    meta = dict(
        schema="public-columnmap-finite8-data-v1",
        qualification="TOKENIZATION_PENDING",
        mode=args.mode,
        original_population_reused=frozen is not None,
        historical_held_now_public=frozen is not None,
        fresh_HELD_claim=False,
        model_calls=0,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python_version=platform.python_version(),
        request_seeds=[r["seed"] for r in requests],
        layout_seed=args.layout_seed if frozen is None else None,
        distinct_requests=len(requests),
        cohorts=len(batches),
        rows_by_cohort=counts,
        max_tokens_by_source_rows=CAPS,
        max_model_len=2048,
        tree_reserve=49,
        EOS_reserve=1,
        request_filtering=False,
        resampling=False,
        layout_rule="four-class cyclic offsets in blocks of four",
        input_derived_oracles_agree=True,
        provenance=PROVENANCE,
        prefix_sha256=PREFIX_SHA256,
        files={name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()},
    )
    payloads["metadata.json"] = encoded(meta)
    if service_size is not None:
        payloads.update(service_payloads(requests, batches, oracles, service_size))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for name, value in payloads.items():
        target = out / name
        if target.parent != out:
            target.parent.mkdir(exist_ok=True)
        with target.open("xb") as f:
            f.write(value)
    return dict(
        output=str(out),
        distinct_requests=len(requests),
        cohorts=len(batches),
        qualification="TOKENIZATION_PENDING",
        mode=args.mode,
        model_calls=0,
    )


class SelfCheck(unittest.TestCase):
    def test_original_prefix_and_explicit_oracle_example(self):
        self.assertEqual(sha(PREFIX), PREFIX_SHA256)
        prompt = PREFIX + "000000000001,Lima,Basic,Create\n000000000002,Oslo,Plus,Renew"
        expected = "action|tier|city|row_id\nCreate|Basic|Lima|000000000001\nRenew|Plus|Oslo|000000000002"
        self.assertEqual(expected_csv(prompt), expected)
        self.assertEqual(expected_split(prompt), expected)

    def test_complete_population_and_strict_output(self):
        requests, batches, oracles, counts = make_population(3, 41, 5001)
        self.assertEqual(len(requests), 24)
        self.assertEqual([g for b in batches for g in b["groups"]], [r["group"] for r in requests])
        self.assertEqual(len({r["prompt_sha256"] for r in requests}), 24)
        for row, answer in zip(requests, oracles):
            expected = answer["expected_text"]
            self.assertTrue(grade(row["text"], expected)["passed"])
            for wrong in (expected + "\n", expected[:-1], "```\n" + expected + "\n```"):
                self.assertFalse(grade(row["text"], wrong)["passed"])
            self.assertEqual(row["sampling"]["max_tokens"], CAPS[row["source_row_count"]])
        self.assertTrue(all(Counter(c) == Counter({4: 2, 8: 2, 28: 2, 32: 2}) for c in counts))

    def test_layout_balance_and_separate_request_rng(self):
        counts = layout(8, 9090)
        for start in (0, 4):
            for position in range(8):
                self.assertEqual(sorted(c[position] for c in counts[start : start + 4]), list(ROW_COUNTS))
        state = random.getstate()
        a = make_population(2, 41, 5001)
        self.assertEqual(a, make_population(2, 41, 5001))
        b = make_population(2, 41, 5002)
        for x, y in zip(a[0], b[0]):
            # A layout change alters only how many draws this request consumes.
            px, py = x["text"].split(DELIMITER)[1].splitlines(), y["text"].split(DELIMITER)[1].splitlines()
            self.assertEqual(px[: min(len(px), len(py))], py[: min(len(px), len(py))])
        self.assertEqual(random.getstate(), state)

    def test_duplicate_catalog_id_fails_without_retry(self):
        original = random.Random
        calls = []

        class DuplicateIDs:
            def __init__(self, seed):
                self.rng = original(seed)

            def choice(self, values):
                return self.rng.choice(values)

            def shuffle(self, values):
                return self.rng.shuffle(values)

            def getrandbits(self, bits):
                calls.append(bits)
                return 0

        with patch.object(random, "Random", DuplicateIDs), self.assertRaisesRegex(ValueError, "without resampling"):
            make_population(1, 41, 5001)
        self.assertEqual(calls, [48, 48])

    def test_malformed_inputs_are_rejected_by_both_oracles(self):
        for payload in (
            "same,Lima,Basic,Create\nsame,Oslo,Plus,Renew",
            "id1,Lima,Basic\nid2,Oslo,Plus,Renew",
            'id1,"Li,ma",Basic,Create\nid2,Oslo,Plus,Renew',
        ):
            for oracle in (expected_csv, expected_split):
                with self.assertRaises(ValueError):
                    oracle(PREFIX + payload)
        with self.assertRaises(ValueError):
            make_population(0, 41, 5001)
        with self.assertRaises(ValueError):
            make_population(True, 41, 5001)

    def test_default_dry_performs_no_file_io_or_backend_import(self):
        with (
            patch.object(Path, "open", side_effect=AssertionError("Unexpected file access")),
            patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected output creation")),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(main([]), 0)
        self.assertEqual(json.loads(out.getvalue())["status"], "DRY_DATA_PLAN_ONLY")
        self.assertFalse({"torch", "torch_npu", "vllm", "vllm_ascend", "transformers"} & set(sys.modules))

    def test_explicit_historical_layout_reproduction_and_fail_closed(self):
        frozen = json.loads(Path(__file__).with_name("v36_held48_layout.json").read_text())
        requests, batches, _, counts = make_population(6, 0, 0, frozen_layout=frozen)
        self.assertEqual(len(requests), 48)
        self.assertEqual(len(batches), 6)
        self.assertEqual(counts, frozen["rows_by_cohort"])
        bad = dict(frozen, ordered_prompt_hashes_sha256="0" * 64)
        with self.assertRaises(ValueError):
            make_population(6, 0, 0, frozen_layout=bad)

    def test_reproduction_writer_keeps_all48_without_materializing_files(self):
        buffers, original_open = {}, Path.open

        class Buffer(io.BytesIO):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def __exit__(self, *args):
                buffers[self.name] = self.getvalue()
                self.close()

        def opened(path, mode="r", *args, **kwargs):
            return Buffer(path.name) if mode == "xb" else original_open(path, mode, *args, **kwargs)

        args = argparse.Namespace(
            mode="reproduce-v36-held48",
            layout=None,
            cohorts=3,
            seed=12345,
            layout_seed=67890,
            output="UNCREATED_CPU_FIXTURE",
        )
        with patch.object(Path, "mkdir"), patch.object(Path, "open", opened):
            result = write_population(args)
        self.assertEqual((result["distinct_requests"], result["cohorts"]), (48, 6))
        self.assertEqual(len(json.loads(buffers["requests.json"])), 48)
        meta = json.loads(buffers["metadata.json"])
        self.assertEqual(meta["cohorts"], 6)
        self.assertTrue(meta["historical_held_now_public"])
        self.assertFalse(meta["fresh_HELD_claim"])

    def test_service_slices_reassemble_all_bytes_without_another_draw(self):
        def capture(mode, size):
            buffers, original_open = {}, Path.open

            class Buffer(io.BytesIO):
                def __init__(self, name):
                    super().__init__()
                    self.name = name

                def __exit__(self, *args):
                    buffers[self.name] = self.getvalue()
                    self.close()

            def opened(path, mode="r", *args, **kwargs):
                return Buffer(path.as_posix()) if mode == "xb" else original_open(path, mode, *args, **kwargs)

            args = argparse.Namespace(
                mode=mode,
                layout=None,
                cohorts=6,
                seed=41,
                layout_seed=5001,
                output="UNCREATED_SERVICE_FIXTURE",
                cohorts_per_service=size,
            )
            with (
                patch.object(Path, "mkdir"),
                patch.object(Path, "open", opened),
                patch.object(sys.modules[__name__], "make_population", wraps=make_population) as draw,
            ):
                write_population(args)
            self.assertEqual(draw.call_count, 1)
            return {str(Path(name).relative_to(args.output)): value for name, value in buffers.items()}

        for mode in ("new-seeds", "reproduce-v36-held48"):
            original, split = capture(mode, None), capture(mode, 2)
            self.assertEqual(original, {name: split[name] for name in original})
            self.assertEqual(len(split), 13)
            for name in ("requests.json", "batches.json", "oracles.json"):
                merged = [row for index in range(3) for row in json.loads(split[f"S{index:02d}/{name}"])]
                self.assertEqual(encoded(merged), original[name])

    def test_service_slices_reject_bad_sizes_and_ownership(self):
        requests, batches, oracles, _ = make_population(6, 41, 5001)
        for size in (0, -1, True, 2.0, "2", 4, 7):
            with self.subTest(size=size), self.assertRaises(ValueError):
                service_payloads(requests, batches, oracles, size)
        for bad in (oracles[:-1], list(reversed(oracles)), [oracles[0]] + oracles[1:-1] + [oracles[0]]):
            with self.assertRaisesRegex(ValueError, "ownership"):
                service_payloads(requests, batches, bad, 2)

    def test_invalid_service_size_fails_before_draw_or_output(self):
        with (
            patch.object(sys.modules[__name__], "make_population", side_effect=AssertionError("Unexpected draw")),
            patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected output")),
            self.assertRaises(ValueError),
        ):
            main(["--generate", "--cohorts", "6", "--cohorts-per-service", "4", "--output", "UNCREATED"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--layout-seed", type=int, default=67890)
    parser.add_argument("--cohorts", type=int, default=3)
    parser.add_argument("--cohorts-per-service", type=int, help="Also write ordered S00... slices; must divide cohorts")
    parser.add_argument("--mode", choices=("new-seeds", "reproduce-v36-held48"), default="new-seeds")
    parser.add_argument("--layout", type=Path, help="Explicit historical layout JSON; used only in reproduction mode")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    validate_service_size(args.cohorts_per_service, 6 if args.mode == "reproduce-v36-held48" else args.cohorts)
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfCheck))
        return 0 if result.wasSuccessful() else 1
    if args.generate:
        require(args.output is not None, "--generate requires a fresh --output directory")
        value = write_population(args)
    else:
        value = dict(
            status="DRY_DATA_PLAN_ONLY",
            mode=args.mode,
            seed=args.seed,
            layout_seed=args.layout_seed,
            cohorts=6 if args.mode == "reproduce-v36-held48" else args.cohorts,
            distinct_requests=48 if args.mode == "reproduce-v36-held48" else 8 * args.cohorts,
            files_created=0,
            model_calls=0,
            tokenizer_loaded=False,
        )
    print(json.dumps(value, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
