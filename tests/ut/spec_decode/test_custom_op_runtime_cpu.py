# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check early binding and a later caller without loading device libraries."""

import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SOURCE = Path(__file__).resolve().parents[3] / "benchmarks/amtb/custom_op_runtime.py"


class CustomOpRuntimeTests(unittest.TestCase):
    def test_first_binding_is_canonical_and_process_local(self):
        entry = runpy.run_path(str(SOURCE))
        module = SimpleNamespace(check_custom_op_package=lambda: Path("/canonical/vendor"))
        with (
            mock.patch.dict(
                os.environ, {"ASCEND_CUSTOM_OPP_PATH": "/alias/vendor", "LD_LIBRARY_PATH": "/sdk"}, clear=True
            ),
            mock.patch.dict(sys.modules, {"run_nodes": module}),
        ):
            receipt = entry["prepare_custom_op_environment"]()
            self.assertTrue(receipt["prepared_before_torch"])
            self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"], "/canonical/vendor")
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/canonical/vendor/op_api/lib:/sdk")

    def test_late_first_binding_fails(self):
        entry = runpy.run_path(str(SOURCE))
        with (
            mock.patch.dict(sys.modules, {"torch": object()}),
            self.assertRaisesRegex(RuntimeError, "before importing"),
        ):
            entry["prepare_custom_op_environment"]()

    def test_prepared_binding_can_be_reused_after_torch_import(self):
        entry = runpy.run_path(str(SOURCE))
        module = SimpleNamespace(check_custom_op_package=lambda: Path("/canonical/vendor"))
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.dict(sys.modules, {"run_nodes": module}):
            entry["prepare_custom_op_environment"]()
            with mock.patch.dict(sys.modules, {"torch": object()}):
                self.assertTrue(entry["prepare_custom_op_environment"]()["reused"])


if __name__ == "__main__":
    unittest.main()
