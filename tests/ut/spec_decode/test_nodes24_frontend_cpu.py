# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the public N24 command boundary before benchmark or SDK import."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FRONTEND = runpy.run_path(str(ROOT / "benchmarks/amtb/run_nodes24.py"))


class Nodes24FrontendTests(unittest.TestCase):
    def test_default_off_is_native24_and_on_binds_history_profile(self):
        build = FRONTEND["continuous_argv"]
        off = build(["--output", "result"])
        self.assertEqual(off[off.index("--amtb") + 1], "OFF")
        self.assertEqual(off[off.index("--native-budget") + 1], "24")
        self.assertNotIn("--amtb-profile", off)
        on = build(["--amtb", "ON", "--output", "result"])
        self.assertEqual(on[on.index("--amtb-profile") + 1], "fixed_nodes24_v1")
        self.assertEqual(on[on.index("--target-numerics") + 1], FRONTEND["NUMERICS"])
        self.assertEqual(on[-2:], ["--output", "result"])

    def test_internal_f0_keeps_fixed_profile_and_native_selector(self):
        args = FRONTEND["continuous_argv"](["--amtb", "ON", "--node-selector", "native"])
        self.assertEqual(args[args.index("--node-selector") + 1], "native")
        self.assertEqual(args[args.index("--amtb-profile") + 1], "fixed_nodes24_v1")

    def test_overrides_abbreviations_and_wrong_mode_fail_before_load(self):
        rejected = [
            ["--native-budget", "48"],
            ["--native-b=48"],
            ["--fixed-budget", "24"],
            ["--hard-budget-cap", "24"],
            ["--amtb-prof=fixed_nodes24_v1"],
            ["--calibration-profile", "old.json"],
            ["--target-num=native"],
            ["--tree-back", "fixed_binary_bfs"],
            ["--target-only"],
            ["--reference-cand"],
            ["--live-reclaim"],
            ["--context", "4096"],
            ["--max-num-seqs", "9"],
            ["--context=2048", "--cont=2048"],
            ["--amtb", "OFF", "--node-selector", "history_direct_v1"],
        ]
        for argv in rejected:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                FRONTEND["continuous_argv"](argv)


if __name__ == "__main__":
    unittest.main()
