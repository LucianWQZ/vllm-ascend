# SPDX-License-Identifier: Apache-2.0
"""SDK-free Draft SWA live-page consumers; no AMTB/profile-test dependency.

The actual gather Python wrapper and attention methods execute with CPU tensors;
only the device kernel launch and FIA operation are spies.
"""

import ast
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_v1.py"


class TestDraftSwaLivePages(unittest.TestCase):
    """Real CPU tensor/metadata consumers; the Triton launch and FIA are spies."""

    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch

    def setUp(self):
        from unittest.mock import patch

        torch = self.torch
        self.extra = SimpleNamespace(capturing=False, is_draft_model=False)
        self.gathers, self.fia_calls = [], []

        def launch(cache, indices, out, *args, **kwargs):
            self.gathers.append((cache, indices.clone(), out, args, kwargs))
            # CPU reference payload, not a claim about device kernel results.
            out.zero_()
            for row, index in enumerate(indices[:, 0].tolist()):
                if 0 <= index < cache.shape[0]:
                    out[row].copy_(cache[index])

        kernel_type = type("LaunchSpy", (), {"__getitem__": lambda _, grid: launch})
        kernel = kernel_type()
        transport_source = SOURCE.parents[1] / "ops/triton/spec_decode/tree/kv_transport.py"
        transport_tree = ast.parse(transport_source.read_text())
        transport_nodes = [
            node
            for node in transport_tree.body
            if getattr(node, "name", None) in ("_validate_tree_cache_rows", "gather_tree_cache_rows")
        ]
        transport = dict(
            torch=torch,
            math=math,
            triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
            _gather_tree_cache_rows_kernel=kernel,
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=transport_nodes, type_ignores=[])),
                str(transport_source),
                "exec",
            ),
            transport,
        )
        self.patch = patch.dict(
            sys.modules,
            {
                "vllm_ascend.ops.triton.spec_decode.tree.kv_transport": SimpleNamespace(
                    gather_tree_cache_rows=transport["gather_tree_cache_rows"]
                )
            },
        )
        self.patch.start()
        tree = ast.parse(SOURCE.read_text())
        owner = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendAttentionBackendImpl"
        )
        methods = [
            node
            for node in owner.body
            if getattr(node, "name", None) in ("_draft_swa_live_pages", "forward_fused_infer_attention")
        ]
        owner.bases, owner.keywords, owner.decorator_list, owner.body = [], [], [], methods

        def fia(**kwargs):
            self.fia_calls.append(kwargs)
            return kwargs["query"].clone(), None

        namespace = dict(
            torch=torch,
            _EXTRA_CTX=self.extra,
            torch_npu=SimpleNamespace(npu_fused_infer_attention_score=fia),
            AscendAttentionState=SimpleNamespace(PrefillNoCache=0, DecodeOnly=1),
            AttentionType=SimpleNamespace(ENCODER_DECODER="encoder_decoder"),
        )
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=[future, owner], type_ignores=[])), str(SOURCE), "exec"),
            namespace,
        )
        self.impl = namespace["AscendAttentionBackendImpl"]()
        self.impl.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            speculative_config=SimpleNamespace(enforce_eager=True),
            quant_config=None,
        )
        self.impl.sinks, self.impl.sliding_window = None, 16
        self.impl.use_bnsd_kv_cache, self.impl.enable_c8_quant = False, False
        self.impl.kv_cache_dtype = torch.bfloat16
        self.impl.num_heads, self.impl.num_kv_heads, self.impl.head_size, self.impl.scale = 2, 1, 4, 0.5
        self.pool = torch.arange(8 * 3 * 2 * 4).reshape(8, 3, 2, 4).to(torch.bfloat16)
        self.key, self.value = self.pool[:, 0], self.pool[:, 2]
        self.query = torch.arange(5 * 2 * 4).reshape(5, 2, 4).to(torch.bfloat16)
        self.table = torch.tensor([[0, 2, -1], [2, 8, 10]], dtype=torch.int32)
        self.kv_lens = [3, 2]
        self.metadata = SimpleNamespace(causal=False, actual_seq_lengths_q=[2, 5], attn_state=1)
        self.mask = object()
        self.impl._get_fia_mask_params = lambda metadata, device: (self.mask, 4, 15, 15)
        self.impl._get_fia_params = lambda *args: (self.key, self.value, 2, self.table, self.kv_lens)

    def tearDown(self):
        self.patch.stop()

    def compact(self):
        return self.impl._draft_swa_live_pages(
            self.query, self.key, self.value, self.table, 2, self.metadata, self.kv_lens
        )

    def test_real_gather_wrapper_preserves_duplicate_and_invalid_page_mapping(self):
        torch = self.torch
        for dtype in (torch.int32, torch.int64):
            self.table = self.table.to(dtype)
            before = self.pool.clone()
            key, value, table = self.compact()
            torch.testing.assert_close(table, torch.tensor([[0, 1, -1], [3, 8, 10]], dtype=dtype))
            for old, new in ((self.key, key), (self.value, value)):
                self.assertEqual(new.shape, (6, 2, 4))
                self.assertTrue(new.is_contiguous())
                torch.testing.assert_close(new[0], old[0])
                torch.testing.assert_close(new[1], old[2])
                torch.testing.assert_close(new[3], old[2])
                torch.testing.assert_close(new[[2, 4, 5]], torch.zeros_like(new[[2, 4, 5]]))
            torch.testing.assert_close(before, self.pool)
            self.assertTrue(torch.equal((self.table >= 0) & (self.table < 8), (table >= 0) & (table < 6)))
        self.assertEqual(len(self.gathers), 4)
        self.assertEqual(self.gathers[0][4]["CACHE_STRIDES"], (self.key.stride(0),))
        self.assertEqual(self.gathers[0][4]["CACHE_SIZES"], (8,))

    def test_actual_forward_preserves_every_other_fia_argument(self):
        torch = self.torch
        for quant in (object(), None):
            self.impl.vllm_config.quant_config = quant
            output = torch.empty_like(self.query)
            result = self.impl.forward_fused_infer_attention(self.query, self.key, self.value, self.metadata, output)
            self.assertIs(result, output)
            torch.testing.assert_close(result, self.query)
        old, new = self.fia_calls
        for name in old.keys() - {"key", "value", "block_table", "query"}:
            self.assertIs(old[name], new[name])
        for name in ("shape", "dtype", "device"):
            self.assertEqual(getattr(old["query"], name), getattr(new["query"], name))
        self.assertEqual(old["query"].data_ptr(), new["query"].data_ptr())
        self.assertEqual(new["input_layout"], "TND")
        self.assertEqual((new["sparse_mode"], new["pre_tokens"], new["next_tokens"]), (4, 15, 15))
        self.assertIs(old["key"], self.key)
        self.assertIsNot(new["key"], self.key)

    def test_role_flag_does_not_change_the_read_only_page_mapping(self):
        torch = self.torch
        expected = None
        before = self.pool.clone()
        for draft in (False, True, None):
            with self.subTest(is_draft_model=draft):
                self.extra.is_draft_model = draft
                result = self.compact()
                self.assertIsNot(result[0], self.key)
                self.assertIsNot(result[1], self.value)
                self.assertIsNot(result[2], self.table)
                if expected is not None:
                    for old, new in zip(expected, result):
                        self.assertTrue(torch.equal(old, new))
                expected = result
                self.assertTrue(torch.equal(before, self.pool))
        self.assertEqual(len(self.gathers), 6)

    def test_unsupported_context_and_unknown_geometry_keep_original_objects(self):
        torch = self.torch
        changes = (
            lambda: setattr(self.extra, "capturing", True),
            lambda: setattr(self.extra, "capturing", None),
            lambda: setattr(self.impl.vllm_config.model_config, "enforce_eager", False),
            lambda: setattr(self.impl.vllm_config.speculative_config, "enforce_eager", False),
            lambda: setattr(self.impl.vllm_config, "quant_config", object()),
            lambda: setattr(self.impl, "sinks", object()),
            lambda: setattr(self.impl, "sliding_window", None),
            lambda: setattr(self.impl, "use_bnsd_kv_cache", True),
            lambda: setattr(self.impl, "enable_c8_quant", True),
            lambda: setattr(self.impl, "kv_cache_dtype", torch.float16),
            lambda: setattr(self.metadata, "causal", True),
            lambda: setattr(self, "query", self.query.float()),
            lambda: setattr(self, "value", self.value.float()),
            lambda: setattr(self, "key", self.key.transpose(1, 2)),
            lambda: setattr(self, "table", self.table.float()),
            lambda: setattr(self, "table", self.table.repeat(2, 1)),  # M>N
            lambda: setattr(self, "table", self.table[:0]),
            lambda: setattr(self, "table", None),
            lambda: setattr(self, "kv_lens", [3, 7]),
            lambda: setattr(self, "kv_lens", torch.tensor([3, 2])),
            lambda: setattr(self.metadata, "actual_seq_lengths_q", [5]),
            lambda: setattr(self.metadata, "actual_seq_lengths_q", [5, 2]),
        )
        for change in changes:
            with self.subTest(change=change):
                self.tearDown()
                self.setUp()
                change()
                key, value, table = self.compact()
                self.assertIs(key, self.key)
                self.assertIs(value, self.value)
                self.assertIs(table, self.table)
                self.assertEqual(self.gathers, [])
        self.tearDown()
        self.setUp()
        self.key, self.value = self.key.contiguous(), self.value.contiguous()
        key, value, table = self.compact()
        self.assertIs(key, self.key)
        self.assertIs(value, self.value)
        self.assertIs(table, self.table)

    def test_invalid_partition_at_equal_capacity_and_no_device_readback(self):
        torch = self.torch
        self.table = torch.tensor([[0, 1, 7, -1], [2, 8, 9, -7]], dtype=torch.int32)
        key, _, table = self.compact()
        self.assertEqual(key.shape[0], 8)  # M=N is supported without renaming invalid IDs.
        torch.testing.assert_close(table, torch.tensor([[0, 1, 2, -1], [4, 8, 9, -7]], dtype=torch.int32))
        tree = ast.parse(SOURCE.read_text())
        method = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_draft_swa_live_pages"
        )
        calls = {
            node.func.attr
            for node in ast.walk(method)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertFalse(calls & {"item", "cpu", "tolist", "numpy", "synchronize", "index_select", "contiguous"})
        self.assertNotIn("amtb_profile", ast.unparse(method))


if __name__ == "__main__":
    unittest.main()
