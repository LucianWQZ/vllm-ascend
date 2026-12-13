# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind public node budgets before loading a model or device plugin."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path

ENTRY = runpy.run_path(str(Path(__file__).resolve().parents[3] / "benchmarks/amtb/run_nodes.py"))


class NodeFrontendTests(unittest.TestCase):
    def test_on_binds_matching_physical_budget_and_profile(self):
        for budget in (15, 24):
            with self.subTest(budget=budget):
                argv = ENTRY["continuous_argv"](["--amtb", "ON", "--budget", str(budget)])
                self.assertEqual(argv[argv.index("--native-budget") + 1], str(budget))
                self.assertEqual(argv[argv.index("--amtb-profile") + 1], f"fixed_nodes{budget}_v1")
                self.assertEqual(argv[argv.index("--target-numerics") + 1], ENTRY["NUMERICS"])

    def test_off_uses_chosen_native_capacity(self):
        for budget in (15, 24):
            argv = ENTRY["continuous_argv"](["--amtb", "OFF", "--budget", str(budget)])
            self.assertEqual(argv[argv.index("--native-budget") + 1], str(budget))
            self.assertNotIn("--amtb-profile", argv)
            self.assertNotIn("--node-selector", argv)

    def test_same_budget_execution_control_is_optional(self):
        argv = ENTRY["continuous_argv"](
            ["--amtb", "ON", "--budget", "15", "--node-selector", "conditional_execution_identity_v1"]
        )
        self.assertEqual(argv[argv.index("--node-selector") + 1], "conditional_execution_identity_v1")
        self.assertEqual(argv[argv.index("--amtb-profile") + 1], "fixed_nodes15_v1")

    def test_unsupported_or_overriding_options_fail_before_load(self):
        for argv in (
            ["--budget", "32"],
            ["--amtb", "OFF", "--node-selector", "history_direct_v1"],
            ["--native-budget", "48"],
            ["--amtb-profile", "continuous_v2"],
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ENTRY["continuous_argv"](argv)


if __name__ == "__main__":
    unittest.main()
