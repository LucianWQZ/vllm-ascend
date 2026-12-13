# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loaded arithmetic metadata is observed, without executing or installing it."""

import ast
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
MODE = "qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4"


def forbidden(*args, **kwargs):
    raise AssertionError("Status must not execute numerical methods")


class FixedRowTargetLinearMethod:
    apply = forbidden
    _target_row_tile = 16


class FixedRowTargetHeadMethod:
    apply = forbidden
    _target_row_tile = 16


def fixture():
    source = ROOT / "vllm_ascend/worker/v2/spec_decode/tree/runtime_status.py"
    function = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "common_numerics_status"
    )
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    linear = NS(
        weight=NS(ndim=2, dtype="torch.bfloat16"),
        quant_method=FixedRowTargetLinearMethod(),
        skip_weight_nz_conversion=True,
    )
    head = NS(
        weight=NS(ndim=2, dtype="torch.bfloat16"),
        quant_method=FixedRowTargetHeadMethod(),
        skip_weight_nz_conversion=True,
    )
    norm = NS(_target_numerics=MODE, forward_oot=forbidden)
    attention = NS(impl=NS(_target_numerics=MODE, forward_impl=forbidden))
    actual_modules = [
        ("language_model.model.layers.0.linear_attn.out_proj", linear),
        ("language_model.lm_head", head),
        ("language_model.model.layers.0.input_layernorm", norm),
        ("language_model.model.layers.3.self_attn.attn", attention),
        ("visual.projection", linear),
    ]
    draft = NS(lm_head=head, named_modules=lambda: [("lm_head", head)])
    runner = NS(
        req_states=NS(req_id_to_index={}),
        execute_model_state=None,
        model=NS(named_modules=lambda: actual_modules, language_model=NS(lm_head=head)),
        speculator=NS(model=draft, budget=24, tree=NS(tokens=NS(shape=(8, 24)))),
    )
    worker = NS(model_runner=runner, rank=1)
    sdk = ModuleType("torch_npu")
    calls = []
    sdk.get_npu_format = lambda weight: calls.append(weight) or 2
    core, ascend = ModuleType("vllm"), ModuleType("vllm_ascend")
    core.__file__, ascend.__file__ = "actual/core/__init__.py", "actual/ascend/__init__.py"
    config = ModuleType("vllm_ascend.ascend_config")
    config.get_ascend_config = lambda: NS(target_numerics=MODE, requested_matrix_count=999)
    modules = {sdk.__name__: sdk, core.__name__: core, ascend.__name__: ascend, config.__name__: config}
    return namespace[function.name], worker, modules, calls, linear, head


class CommonNumericsStatusTests(unittest.TestCase):
    def test_actual_bindings_and_alias_are_read_without_installing_methods(self):
        status, worker, modules, calls, linear, head = fixture()
        before = (linear.quant_method, head.quant_method)
        with patch.dict("sys.modules", modules):
            result = status(worker)
        self.assertEqual(result["matrix_count"], 2)
        self.assertEqual(
            result["matrix_method_counts"], {"FixedRowTargetLinearMethod": 1, "FixedRowTargetHeadMethod": 1}
        )
        self.assertEqual(result["matrix_format_counts"], {"2": 2})
        self.assertEqual(result["decoder_row_tile_counts"], {"16": 1})
        self.assertEqual(result["head_row_tile_counts"], {"16": 1})
        self.assertEqual(result["marked_norm_site_count"], 1)
        self.assertEqual(result["marked_full_attention_count"], 1)
        self.assertTrue(result["actual_shared_head_alias"])
        self.assertEqual(result["draft_fixed_nonhead"], [])
        self.assertEqual(result["physical_capacity"], 24)
        self.assertEqual(len(calls), 2)
        self.assertIs(linear.quant_method, before[0])
        self.assertIs(head.quant_method, before[1])

    def test_tile_metadata_observes_actual_method_instead_of_requested_config(self):
        status, worker, modules, _, linear, head = fixture()
        linear.quant_method._target_row_tile = 64
        before = (linear.quant_method, head.quant_method)
        with patch.dict("sys.modules", modules):
            result = status(worker)
        self.assertEqual(result["decoder_row_tile_counts"], {"64": 1})
        self.assertEqual(result["head_row_tile_counts"], {"16": 1})
        self.assertIs(linear.quant_method, before[0])
        self.assertIs(head.quant_method, before[1])

    def test_busy_worker_is_rejected_before_format_inspection(self):
        for active in (False, True):
            status, worker, modules, calls, _, _ = fixture()
            if active:
                worker.model_runner.execute_model_state = object()
            else:
                worker.model_runner.req_states.req_id_to_index["resident"] = 0
            with patch.dict("sys.modules", modules), self.assertRaisesRegex(RuntimeError, "idle"):
                status(worker)
            self.assertEqual(calls, [])

    def test_target_only_has_no_fabricated_drafter_or_capacity(self):
        status, worker, modules, _, _, _ = fixture()
        worker.model_runner.speculator = None
        with patch.dict("sys.modules", modules):
            result = status(worker)
        self.assertTrue(result["speculator_is_none"])
        self.assertFalse(result["actual_shared_head_alias"])
        self.assertIsNone(result["actual_budget"])
        self.assertIsNone(result["physical_capacity"])


if __name__ == "__main__":
    unittest.main()
