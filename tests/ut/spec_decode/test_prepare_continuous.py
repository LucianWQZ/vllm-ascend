# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only public DEV preparation checks; no model or hardware evidence."""

import contextlib
import importlib.util
import io
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_BENCH = Path(__file__).resolve().parents[3] / "benchmarks/amtb"
_SPEC = importlib.util.spec_from_file_location("_prepare_continuous_cpu", _BENCH / "prepare_continuous.py")
P = importlib.util.module_from_spec(_SPEC)
with patch.object(sys, "path", [str(_BENCH), *sys.path]):
    _SPEC.loader.exec_module(P)


def args(**changes):
    return SimpleNamespace(
        **dict(
            preset="smoke",
            seed=20261207,
            warmup_seed=20262207,
            layout_seed=907,
            order_seed=19,
            model="./target",
            draft="./draft",
        )
        | changes
    )


class TestPrepareContinuous(unittest.TestCase):
    def test_reproducible_unique_single_tasks_without_answer_leakage(self):
        for preset, count in P.PRESET_COUNTS.items():
            payloads, metadata = P.prepare(args(preset=preset))
            self.assertEqual(payloads, P.prepare(args(preset=preset))[0])
            rows = json.loads(payloads["requests.json"])
            warm = json.loads(payloads["warmup_requests.json"])
            self.assertEqual((len(rows), len(warm)), (count, 8))
            self.assertEqual(Counter(r["source_row_count"] for r in rows), {n: count // 4 for n in (4, 8, 28, 32)})
            self.assertEqual(len({r["group"] for r in rows + warm}), count + 8)
            self.assertEqual(len({r["prompt_sha256"] for r in rows + warm}), count + 8)
            self.assertTrue({r["seed"] for r in rows}.isdisjoint(r["seed"] for r in warm))
            for row in rows + warm:
                self.assertNotIn("expected_text", row)
                self.assertNotIn(P.columnmap.expected_csv(row["text"]), row["text"])
                self.assertEqual(len(row["text"].split(P.columnmap.DELIMITER)[1].splitlines()), row["source_row_count"])
            self.assertFalse(metadata["fresh_HELD_claim"])

    def test_order_seed_changes_only_order_of_whole_population(self):
        a = json.loads(P.prepare(args())[0]["requests.json"])
        b = json.loads(P.prepare(args(order_seed=20))[0]["requests.json"])
        self.assertNotEqual(a, b)
        self.assertEqual(sorted(a, key=lambda r: r["group"]), sorted(b, key=lambda r: r["group"]))

    def test_fixed_external_arrivals_cover_all_requests_and_burst(self):
        for preset in P.PRESET_COUNTS:
            files, _ = P.prepare(args(preset=preset))
            rows, arrivals = json.loads(files["requests.json"]), json.loads(files["arrivals.json"])
            self.assertEqual([r["group"] for r in rows], [r["group"] for r in arrivals])
            self.assertEqual([r["at_s"] for r in arrivals], sorted({r["at_s"] for r in arrivals}))
            quarter = len(rows) // 4
            self.assertEqual(
                [r["phase"] for r in arrivals],
                ["stable"] * quarter + ["burst"] * (2 * quarter) + ["recovery"] * quarter,
            )
            for before, after in zip(arrivals, arrivals[1:]):
                self.assertAlmostEqual(after["at_s"] - before["at_s"], P.ARRIVAL_INTERVALS[after["phase"]])
            self.assertLess(P.ARRIVAL_INTERVALS["burst"], P.ARRIVAL_INTERVALS["stable"])

    def test_dry_cli_does_not_create_output(self):
        output = Path("UNCREATED_CONTINUOUS_UNIT_TEST_OUTPUT")
        self.assertFalse(output.exists())
        with (
            patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected output creation")),
            contextlib.redirect_stdout(io.StringIO()) as capture,
        ):
            self.assertEqual(P.main(["--model", "./target", "--draft", "./draft", "--output", str(output)]), 0)
        self.assertEqual(json.loads(capture.getvalue())["files_created"], 0)
        self.assertFalse(output.exists())

    def test_overlapping_seed_ranges_rejected_without_resampling(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            P.prepare(args(warmup_seed=20261208))
