# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production environment bootstrap without importing torch."""

import ast
import os
import unittest
from pathlib import Path
from unittest import mock


def bootstrap():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/utils.py"
    tree = ast.parse(source.read_text())
    names = {"_prepend_env_path", "bootstrap_custom_op_env"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == 2
    namespace = dict(os=os, _CUSTOM_OP_BASE_DIR="/selected/alias", _CUSTOM_OP_VENDOR_DIR="custom_transformer")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["bootstrap_custom_op_env"]


class CustomOpEnvironmentTests(unittest.TestCase):
    def test_bootstrap_registers_canonical_package(self):
        function = bootstrap()
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(os.path, "realpath", return_value="/canonical/vendor"),
            mock.patch.object(os.path, "exists", return_value=True),
        ):
            function(include_vendor_lib=True)
            self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"], "/canonical/vendor")
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/canonical/vendor/op_api/lib")

    def test_spawn_inheritance_keeps_canonical_early_binding(self):
        function = bootstrap()
        environment = dict(ASCEND_CUSTOM_OPP_PATH="/canonical/vendor", LD_LIBRARY_PATH="/canonical/vendor/op_api/lib")
        with (
            mock.patch.dict(os.environ, environment, clear=True),
            mock.patch.object(os.path, "realpath", return_value="/canonical/vendor"),
            mock.patch.object(os.path, "exists", return_value=True),
        ):
            function(include_vendor_lib=True)
            self.assertEqual(dict(os.environ), environment)


if __name__ == "__main__":
    unittest.main()
