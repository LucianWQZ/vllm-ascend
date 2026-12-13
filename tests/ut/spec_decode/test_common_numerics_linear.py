# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU semantic and per-model binding gates; NPU invariance is a separate gate."""

import importlib.util
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as functional

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("common_linear_under_test", ROOT / "vllm_ascend/ops/stable_linear.py")
LINEAR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LINEAR)


class NativeLinear:
    pass


class NativeHead:
    pass


def model_fixture():
    weight = torch.zeros((2, 3), dtype=torch.bfloat16)
    ba_weight = torch.zeros((48, 5120), dtype=torch.bfloat16)
    modules = [
        (f"model.layers.{index}.linear_attn.in_proj_ba", NS(quant_method=NativeLinear(), weight=ba_weight))
        for index in range(64)
        if index % 4 != 3
    ]
    modules.extend(
        (f"model.layers.{index}.test", NS(quant_method=NativeLinear(), weight=weight)) for index in range(256)
    )
    modules.append(("lm_head", NS(quant_method=NativeHead(), weight=weight)))
    vision = NS(quant_method=NativeLinear(), weight=weight)
    modules.append(("visual.projection", vision))
    model = NS(named_modules=lambda: iter(modules), logits_processor=NS(head_dtype=None))
    linear_module = ModuleType("vllm_ascend.ops.linear")
    linear_module.AscendUnquantizedLinearMethod = NativeLinear
    head_module = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    head_module.UnquantizedEmbeddingMethod = NativeHead
    return model, modules, {linear_module.__name__: linear_module, head_module.__name__: head_module}


class CommonLinearTests(unittest.TestCase):
    def test_fixed_tiles_preserve_rows_bias_shape_and_empty_input(self):
        weight = (torch.arange(35, dtype=torch.float64).reshape(5, 7) % 9 - 4) / 16
        bias = torch.arange(5, dtype=torch.float64) / 32
        for count in (0, 1, 16, 25, 33, 49, 98, 200):
            x = (torch.arange(2 * count * 7, dtype=torch.float64).reshape(2, count, 7) % 13 - 6) / 32
            expected = functional.linear(x, weight, bias)
            for tile in (16, 64):
                with self.subTest(count=count, tile=tile):
                    actual = LINEAR.fixed_row_tile_linear(x, weight, bias, row_tile=tile)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertTrue(torch.equal(actual, expected))

    def test_model_tiles_are_local_with_explicit_ba_and_shared_head_rules(self):
        for tile in (16, 64, 16):
            model, modules, stubs = model_fixture()
            excluded_method = modules[-1][1].quant_method
            with patch.dict("sys.modules", stubs):
                LINEAR.enable_target_reference_matrix_methods(model, decoder_row_tile=tile, head_row_tile=tile)
            self.assertEqual({module.quant_method._target_row_tile for _, module in modules[:48]}, {16})
            self.assertEqual({module.quant_method._target_row_tile for _, module in modules[48:304]}, {tile})
            self.assertEqual(modules[304][1].quant_method._target_row_tile, tile)
            self.assertIs(modules[-1][1].quant_method, excluded_method)
            self.assertEqual(model._target_numerics_matrix_count, 305)
            self.assertEqual(model._target_numerics_decoder_row_tile, tile)

    def test_bad_inventory_is_rejected_before_installing_any_method(self):
        for damage in ("count", "method", "ba_shape", "ba_name"):
            model, modules, stubs = model_fixture()
            if damage == "count":
                modules.pop(0)
            elif damage == "method":
                modules[0][1].quant_method = NativeHead()
            elif damage == "ba_shape":
                modules[0][1].weight = torch.zeros((47, 5120), dtype=torch.bfloat16)
            else:
                modules[0] = ("model.layers.0.unqualified", modules[0][1])
            before = [module.quant_method for _, module in modules]
            with patch.dict("sys.modules", stubs), self.assertRaises(ValueError):
                LINEAR.enable_target_reference_matrix_methods(model, decoder_row_tile=64)
            self.assertTrue(all(module.quant_method is old for (_, module), old in zip(modules, before)))

    def test_undeclared_tiles_are_rejected(self):
        for tile in (0, 1, 32, 128):
            with self.subTest(tile=tile), self.assertRaises(ValueError):
                LINEAR.fixed_row_tile_linear(torch.zeros((1, 7)), torch.zeros((5, 7)), row_tile=tile)


if __name__ == "__main__":
    unittest.main()
