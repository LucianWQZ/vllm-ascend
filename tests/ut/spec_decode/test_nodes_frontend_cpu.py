# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind public node budgets before loading a model or device plugin."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path
from unittest import mock

ENTRY = runpy.run_path(str(Path(__file__).resolve().parents[3] / "benchmarks/amtb/run_nodes.py"))


class NodeFrontendTests(unittest.TestCase):
    def test_incomplete_custom_opp_fails_before_model_import(self):
        with (
            mock.patch.object(Path, "is_dir", return_value=False),
            mock.patch.object(Path, "is_file", return_value=False),
            self.assertRaisesRegex(RuntimeError, "API .so files alone is insufficient"),
        ):
            ENTRY["check_custom_op_package"]("/fixture")

    def test_custom_opp_checks_kernel_binary_beyond_api_library(self):
        def metadata(path, *args, **kwargs):
            if path.name == "add_rms_norm_bias.json":
                return '{"binList":[{"binInfo":{"jsonFilePath":"ascend910_93/kernel.json"}}]}'
            return '{"binFileName":"kernel","binFileSuffix":".o"}'

        with (
            mock.patch.object(Path, "is_dir", return_value=True),
            mock.patch.object(Path, "read_text", metadata),
            mock.patch.object(Path, "is_file", lambda path: path.suffix != ".o"),
            self.assertRaisesRegex(RuntimeError, "kernel.o"),
        ):
            ENTRY["check_custom_op_package"]("/fixture")
        with (
            mock.patch.object(Path, "is_dir", return_value=True),
            mock.patch.object(Path, "read_text", metadata),
            mock.patch.object(Path, "is_file", return_value=True),
        ):
            vendor = ENTRY["check_custom_op_package"]("/fixture")
            self.assertEqual(vendor, Path("/fixture/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"))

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

    def test_prompt_copy_is_the_default_only_for_on_at_15(self):
        bind = ENTRY["continuous_argv"]
        self.assertNotIn("--node-selector", bind([]))
        on = bind(["--amtb", "ON"])
        self.assertEqual(on.count("--node-selector"), 1)
        self.assertEqual(on[on.index("--node-selector") + 1], "history_pair15_v1")
        self.assertNotIn("--node-selector", bind(["--amtb", "ON", "--budget", "24"]))
        old = bind(["--amtb", "ON", "--node-selector", "history_direct_v1"])
        self.assertEqual(old.count("--node-selector"), 1)
        self.assertEqual(old[old.index("--node-selector") + 1], "history_direct_v1")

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
