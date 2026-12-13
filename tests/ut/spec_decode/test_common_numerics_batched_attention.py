# SPDX-License-Identifier: Apache-2.0
"""CPU visibility/packing spies; actual Ascend arithmetic has a TP2 gate."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


class TestBatchedReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.root = Path(__file__).resolve().parents[3]
        cls.source = cls.root / "vllm_ascend/ops/stable_attention_q1b16.py"

    def functions(self, sdk=None):
        nodes = [node for node in ast.parse(self.source.read_text()).body if isinstance(node, ast.FunctionDef)]
        namespace = dict(
            torch=torch,
            torch_npu=SimpleNamespace(npu_fused_infer_attention_score=sdk),
            MAX_VALID_KV=2097,
            MAX_KV_BUCKET=2176,
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(self.source), "exec"), namespace)
        return namespace

    def forward(self, widths, lengths, paths, table, expected):
        calls = []

        def sdk(**options):
            query, key, value = (options[name] for name in ("query", "key", "value"))
            self.assertEqual(options["input_layout"], "BSND")
            self.assertEqual(query.shape, (16, 1, 2, 1))
            self.assertEqual(options["actual_seq_lengths"], [1] * 16)
            self.assertEqual(options["sparse_mode"], 0)
            self.assertEqual(key.shape, value.shape)
            self.assertEqual(key.shape[0], 16)
            self.assertEqual(key.shape[1] % 128, 0)
            result = query.clone()
            for lane, length in enumerate(options["actual_seq_lengths_kv"]):
                if query[lane, 0, 0, 0] == 0:
                    self.assertEqual(length, 1)
                    continue
                row = int(query[lane, 0, 0, 0]) - 10
                keys = key[lane, :length].flatten().tolist()
                self.assertEqual(keys, expected[row])
                self.assertEqual(value[lane, :length].flatten().tolist(), [item + 100 for item in keys])
                result[lane].add_(value[lane, :length].float().sum().to(torch.bfloat16))
                calls.append(row)
            return result, None

        functions = self.functions(sdk)
        count = sum(widths)
        query = torch.zeros(count, 2, 1, dtype=torch.bfloat16)
        query[:, 0, 0] = torch.arange(count) + 10
        query[:, 1, 0] = torch.arange(count) + 30
        output = torch.full_like(query, -1)
        key = (torch.arange(count).reshape(count, 1, 1) if table is None else torch.arange(24).reshape(6, 4, 1, 1)).to(
            torch.bfloat16
        )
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
        metadata = SimpleNamespace(actual_seq_lengths_q=ends, attn_mask=mask, num_decodes=len(paths))
        impl = SimpleNamespace(
            num_heads=2,
            num_kv_heads=1,
            head_size=1,
            scale=0.5,
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(use_cudagraph=False)),
            _get_fia_params=lambda k, v, m, cache: (k, v, 4, None if table is None else torch.tensor(table), lengths),
        )
        functions["canonical_valid_prefix_attention"](impl, query, key, value, None, metadata, output)
        self.assertEqual(sorted(calls), list(range(count)), "Every real query must be consumed exactly once")
        wanted = query.clone()
        for row, keys in enumerate(expected):
            wanted[row].add_(torch.tensor(sum(item + 100 for item in keys), dtype=torch.bfloat16))
        self.assertTrue(torch.equal(output, wanted), "Scatter must preserve semantic query ownership")

    def test_mixed_tree_and_causal_prefill_use_actual_physical_pages(self):
        self.forward(
            [3, 2],
            [5, 5],
            [[[0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 4]]],
            [[2, 4], [3, 1]],
            [[8, 9, 10], [8, 9, 10, 11], [8, 9, 10, 16], [12, 13, 14, 15], [12, 13, 14, 15, 4]],
        )

    def test_uncached_tnd_endpoints_do_not_mix_requests(self):
        self.forward([3, 2], [3, 5], [], None, [[0], [0, 1], [0, 1, 2], [3], [3, 4]])

    def test_one_target_only_query_reads_committed_prefix(self):
        self.forward([1], [6], [], [[3, 2]], [[12, 13, 14, 15, 8, 9]])

    def test_physical_k_for_a_query_is_independent_of_other_queries(self):
        group = self.functions()["b16_visible_batches"]
        alone = list(group([(4, list(range(129)))]))
        mixed = list(group([(1, list(range(1))), (4, list(range(129))), (9, list(range(2097)))]))
        self.assertEqual(alone[0][0], 256)
        selected = [(width, rows) for width, rows in mixed if any(row == 4 for row, _ in rows)]
        self.assertEqual(selected, alone)

    def test_causal_prefill_streams_bounded_batches_and_exact_visibility(self):
        batches = self.functions()["b16_causal_batches"](17, 2048, 2097)
        count = 0
        for bucket, rows in batches:
            self.assertLessEqual(len(rows), 16)
            for row, visible in rows:
                length = 2097 - 2048 + row - 17 + 1
                self.assertEqual(visible, list(range(length)))
                self.assertEqual(bucket, ((length + 127) // 128) * 128)
                count += 1
        self.assertEqual(count, 2048)

    def test_duplicate_semantic_rows_and_unsupported_kv_are_rejected(self):
        group = self.functions()["b16_visible_batches"]
        for rows in [[(3, [0]), (3, [1])], [(0, list(range(2098)))], [(0, [])]]:
            with self.subTest(rows=len(rows)), self.assertRaises(AssertionError):
                list(group(rows))


class TestCommonWorkspaceReserve(unittest.TestCase):
    def test_new_mode_pays_before_kv_planning_and_native_keeps_its_budget(self):
        source = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/worker.py"
        method = next(
            node
            for node in ast.walk(ast.parse(source.read_text()))
            if isinstance(node, ast.FunctionDef) and node.name == "_apply_kv_offload_decode_memory_constraints"
        )
        config = SimpleNamespace(target_numerics="native", sparse_kv_offload_config=SimpleNamespace(enabled=False))
        namespace = dict(
            get_ascend_config=lambda: config,
            GiB_bytes=1024**3,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        worker = SimpleNamespace()
        reserve = namespace[method.name]
        self.assertEqual(reserve(worker, 1024**3), 1024**3)
        self.assertEqual(worker.common_attention_workspace_reserve_bytes, 0)
        config.target_numerics = "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6"
        self.assertEqual(reserve(worker, 1024**3), 896 * 1024**2)
        self.assertEqual(worker.common_attention_workspace_reserve_bytes, 128 * 1024**2)
        with self.assertRaises(ValueError):
            reserve(worker, 128 * 1024**2)


if __name__ == "__main__":
    unittest.main()
