# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual reference's visibility and page routing on CPU.

The SDK spy checks operands and call geometry. Real SDK arithmetic and greedy
equivalence need the separate TP2 reproduction; these tests do not claim them.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


class TestReferenceVisibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/stable_attention_ref.py"

    def forward(self, widths, lengths, paths, table, *, transposed=False):
        calls = []

        def sdk(**options):
            self.assertEqual(options["input_layout"], "BSND")
            self.assertEqual(options["sparse_mode"], 0)
            self.assertEqual(options["actual_seq_lengths"], [1])
            self.assertEqual(options["query"].shape, (1, 1, 2, 1))
            self.assertEqual(options["num_heads"], 2)
            self.assertEqual(options["num_key_value_heads"], 1)
            key, value = options["key"], options["value"]
            self.assertEqual(key.shape, (1, options["actual_seq_lengths_kv"][0], 1, 1))
            self.assertEqual(key.shape, value.shape)
            calls.append((key.flatten().tolist(), value.flatten().tolist()))
            return options["query"], None

        functions = [node for node in ast.parse(self.source.read_text()).body if isinstance(node, ast.FunctionDef)]
        namespace = dict(torch=torch, torch_npu=SimpleNamespace(npu_fused_infer_attention_score=sdk))
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(self.source), "exec"), namespace)
        count = sum(widths)
        query = torch.arange(count * 2).reshape(count, 2, 1).to(torch.bfloat16)
        output = torch.full_like(query, -1)
        if table is None:
            key = torch.arange(count).reshape(count, 1, 1).to(torch.bfloat16)
        else:
            key = torch.arange(24).reshape(6, 4, 1, 1).to(torch.bfloat16)
            if transposed:
                key = key.transpose(1, 2).contiguous()
        value = key + 100
        mask = None
        if paths:
            mask = torch.ones(len(paths), 1, 4, 8, dtype=torch.bool)
            for request, rows in enumerate(paths):
                for row, visible in enumerate(rows):
                    mask[request, 0, row, visible] = False
        ends, total = [], 0
        for width in widths:
            total += width
            ends.append(total)
        metadata = SimpleNamespace(
            actual_seq_lengths_q=ends,
            attn_mask=mask,
            num_decodes=len(paths),
            table=None if table is None else torch.tensor(table, dtype=torch.int32),
        )
        impl = SimpleNamespace(
            num_heads=2,
            num_kv_heads=1,
            head_size=1,
            scale=0.5,
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(use_cudagraph=False)),
            _get_fia_params=lambda k, v, m, cache: (k, v, 4, m.table, lengths),
        )
        if table is None:
            # The real uncached TND interface returns cumulative KV endpoints.
            backend_source = self.source.parents[1] / "attention/attention_v1.py"
            backend = next(
                node
                for node in ast.parse(backend_source.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == "AscendAttentionBackendImpl"
            )
            method = next(
                node for node in backend.body if isinstance(node, ast.FunctionDef) and node.name == "_get_fia_params"
            )
            interface = dict(
                torch=torch,
                AscendMetadata=object,
                AscendAttentionState=SimpleNamespace(PrefillNoCache="initial"),
                AttentionType=SimpleNamespace(ENCODER_DECODER="encoder-decoder"),
            )
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(backend_source), "exec"), interface)
            impl.attn_type = "decoder"
            metadata.attn_state = "initial"
            impl._get_fia_params = interface["_get_fia_params"].__get__(impl)
            self.assertEqual(impl._get_fia_params(key, value, metadata, None)[4], lengths)
        namespace["canonical_valid_prefix_attention"](impl, query, key, value, None, metadata, output)
        self.assertTrue(torch.equal(output, query), "Every semantic output row must be written")
        for keys, values in calls:
            self.assertEqual(values, [key + 100 for key in keys])
        return [keys for keys, _ in calls]

    def test_mixed_decode_prefill_keep_separate_visibility_and_physical_pages(self):
        # The tree mask has one request; the second request has an older causal
        # prefix and two new prefill rows, not another tree mask row.
        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                keys = self.forward(
                    [3, 2],
                    [5, 5],
                    [[[0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 4]]],
                    [[2, 4], [3, 1]],
                    transposed=transposed,
                )
                self.assertEqual(
                    keys, [[8, 9, 10], [8, 9, 10, 11], [8, 9, 10, 16], [12, 13, 14, 15], [12, 13, 14, 15, 4]]
                )

    def test_truncated_tree_query_and_prefill_do_not_read_mask_padding(self):
        self.assertEqual(
            self.forward([1, 3], [3, 5], [[[0, 1, 2]]], [[4, 0], [2, 3]]),
            [[16, 17, 18], [8, 9, 10], [8, 9, 10, 11], [8, 9, 10, 11, 12]],
        )

    def test_two_prefill_requests_are_causal_and_isolated_without_page_table(self):
        self.assertEqual(self.forward([3, 2], [3, 5], [], None), [[0], [0, 1], [0, 1, 2], [3], [3, 4]])

    def test_target_only_query_reads_its_complete_committed_prefix(self):
        self.assertEqual(self.forward([1], [6], [], [[3, 2]]), [[12, 13, 14, 15, 8, 9]])


if __name__ == "__main__":
    unittest.main()
