# SPDX-License-Identifier: Apache-2.0
"""Host regression for bounded page dispatch; real NPU bitcopy is separate."""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


class PageCache:
    """CPU payload with a mocked NPU identity; no device operation is mocked as numerical evidence."""

    def __init__(self, tensor, *, device_type="npu", reject_index_select=False):
        self.tensor = tensor
        self.shape = tensor.shape
        self.ndim = tensor.ndim
        self.dtype = tensor.dtype
        self.device = SimpleNamespace(type=device_type)
        self.reject_index_select = reject_index_select
        self.index_select_calls = 0

    def stride(self, dimension):
        return self.tensor.stride(dimension)

    def new_empty(self, shape):
        return self.tensor.new_empty(shape)

    def index_select(self, dimension, ids):
        self.index_select_calls += 1
        if self.reject_index_select:
            raise AssertionError("Padded NPU cache must not materialize the complete pool")
        return self.tensor.index_select(dimension, ids)


class TestCommonNumericsPageGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/stable_attention_ref.py"
        node = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "dense_cache"
        )
        namespace = dict(torch=torch)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        cls.dense_cache = staticmethod(namespace["dense_cache"])

    def test_padded_pages_copy_only_ordered_prefix_and_keep_duplicate_pages(self):
        storage = torch.arange(5 * 19 + 3, dtype=torch.int16).view(torch.bfloat16)
        tensor = torch.as_strided(storage, (5, 4, 2), (19, 2, 1), storage_offset=3)
        cache = PageCache(tensor, reject_index_select=True)
        ids = torch.tensor([4, 1, 4, -1], dtype=torch.int32)
        calls = []
        module = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.kv_transport")

        def copy_pages(source, indices, output):
            calls.append(indices.clone())
            output.copy_(source.tensor.index_select(0, indices[:, 0]))

        module.gather_tree_cache_rows = copy_pages
        with patch.dict(sys.modules, {module.__name__: module}):
            result = self.dense_cache(cache, ids, 9, 4, 1, 2)
        expected = tensor.index_select(0, ids[:3].long()).reshape(-1, 1, 2)[:9]
        self.assertTrue(torch.equal(result.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)))
        self.assertEqual(cache.index_select_calls, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].tolist(), [[4], [1], [4]])

    def test_cpu_contiguous_and_bnsd_layouts_keep_existing_dispatch(self):
        dense = torch.arange(40, dtype=torch.int16).view(torch.bfloat16).reshape(5, 4, 2)
        padded = torch.as_strided(torch.empty(5 * 19, dtype=torch.bfloat16), (5, 4, 2), (19, 2, 1))
        padded.copy_(dense)
        cases = [
            (PageCache(padded, device_type="cpu"), padded),
            (PageCache(dense), dense),
            (
                PageCache(dense.reshape(5, 4, 1, 2).transpose(1, 2).contiguous()),
                dense.reshape(5, 4, 1, 2).transpose(1, 2).contiguous(),
            ),
        ]
        ids = torch.tensor([3, 1, -1], dtype=torch.int32)
        for cache, original in cases:
            with self.subTest(shape=tuple(original.shape), device=cache.device.type):
                result = self.dense_cache(cache, ids, 6, 4, 1, 2)
                expected = original.index_select(0, ids[:2].long())
                if expected.ndim == 4:
                    expected = expected.transpose(1, 2)
                expected = expected.reshape(-1, 1, 2)[:6]
                self.assertEqual(cache.index_select_calls, 1)
                self.assertTrue(
                    torch.equal(result.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
                )


if __name__ == "__main__":
    unittest.main()
