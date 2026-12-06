# SPDX-License-Identifier: Apache-2.0
"""CPU tests of actual depth forwarding and convolution-window consumers."""

import ast
import importlib.util
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/gdn_attn_builder.py"
TREE = ast.parse(SOURCE.read_text())
BUILDER = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "AscendGDNAttentionMetadataBuilder")
METHODS = {n.name: n for n in BUILDER.body if isinstance(n, ast.FunctionDef)}
HOST = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "AscendGDNHostMetadataBuilder")
MODEL_SOURCE = ROOT / "vllm_ascend/worker/v2/model_states/tree_mamba_hybrid.py"
MODEL = ast.parse(MODEL_SOURCE.read_text())
STATE_NAME = "vllm_ascend.worker.v2.spec_decode.tree.state_rollback"
BUILDER_NAME = "vllm_ascend.ops.gdn_attn_builder"
SPEC = importlib.util.spec_from_file_location(
    "_gdn_current_depths_state_cpu", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/state_rollback.py"
)
STATE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STATE
SPEC.loader.exec_module(STATE)


def load(nodes, filename, **namespace):
    namespace.update(torch=torch, dataclass=dataclass, Any=object)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(filename), "exec"),
        namespace,
    )
    return namespace


CONV = load([METHODS["_build_tree_conv_rows"]], SOURCE)["_build_tree_conv_rows"]
QUALIFY = next(
    n
    for n in ast.walk(METHODS["build"])
    if isinstance(n, ast.If)
    and len(n.body) == 1
    and isinstance(n.body[0], ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "conv_tree_depths" for t in n.body[0].targets)
)
QUALIFY_CODE = compile(ast.fix_missing_locations(ast.Module(body=[QUALIFY], type_ignores=[])), str(SOURCE), "exec")


class CPUBuilder:
    def __init__(self):
        self.use_full_cuda_graph = False
        self.speculative_config = SimpleNamespace(enable_adaptive_verification=False)
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=1
            ),
        )
        self.spec_tree_slots, self.spec_conv_width = 49, 4
        self.spec_conv_window_rows = torch.empty(1)


class BaseMetadata:
    def get_extra_attn_kwargs(self, builder, num_reqs):
        return {"native_marker": num_reqs}


METADATA_NODES = [
    n for n in MODEL.body if getattr(n, "name", None) in ("_pad_batch_rows", "AscendTreeMambaHybridAttnMetadata")
]
METADATA = load(METADATA_NODES, MODEL_SOURCE, MambaHybridAttnMetadata=BaseMetadata)["AscendTreeMambaHybridAttnMetadata"]


class CurrentDepthsTests(unittest.TestCase):
    def setUp(self):
        self.module_patch = patch.dict(
            sys.modules,
            {
                STATE_NAME: STATE,
                BUILDER_NAME: SimpleNamespace(AscendGDNAttentionMetadataBuilder=CPUBuilder),
            },
        )
        self.module_patch.start()

    def tearDown(self):
        self.module_patch.stop()

    def layout(self, widths, chain_rows=()):
        parents = torch.tensor(
            [[(node - 1) // (row + 1) for node in range(1, 49)] for row in range(len(widths))], dtype=torch.int32
        )
        nodes = torch.tensor([width - 1 for width in widths], dtype=torch.int32)
        for row in chain_rows:
            nodes[row] = 0
        depths = STATE.tree_node_parents_depths(parents, nodes, 49)[1][:, 1:].to(torch.int32)
        for row, width in enumerate(widths):
            # Native layout tails may differ from parent-derived tails. They
            # are not consumed; every token before sum(widths) is compared.
            depths[row, width - 1 :] = 0
        for row in chain_rows:
            depths[row] = -77  # Folded chain rows must ignore layout depths.
        return parents, nodes, depths

    def compare(self, parents, nodes, depths, widths, order=None, builder=None):
        order = torch.arange(len(widths)) if order is None else torch.tensor(order)
        selected_widths = torch.tensor(widths, dtype=torch.int32)[order]
        rows = order.numel()
        previous = torch.arange(1, 17, dtype=torch.int32).repeat(len(widths), 1)
        sampled = torch.tensor(([0, 1, 4, 16] * len(widths))[: len(widths)], dtype=torch.int32)
        args = (torch.ones(rows, dtype=torch.int32), parents, nodes, order, previous, sampled)
        builder = builder or CPUBuilder()
        before = [table.clone() for table in (parents, nodes, depths, previous, sampled)]
        with patch.object(STATE, "tree_node_parents_depths", wraps=STATE.tree_node_parents_depths) as rebuild:
            old, old_prefix = CONV(builder, *args, row_widths=selected_widths)
            self.assertEqual(rebuild.call_count, 1)
            new, new_prefix = CONV(builder, *args, row_widths=selected_widths, tree_depths=depths)
            self.assertEqual(rebuild.call_count, 1)
        effective = int(selected_widths.sum())
        self.assertEqual(old.shape, (rows * 49, 4))
        self.assertEqual(new.shape, old.shape)
        torch.testing.assert_close(old[:effective], new[:effective], rtol=0, atol=0)
        torch.testing.assert_close(old_prefix, new_prefix, rtol=0, atol=0)
        torch.testing.assert_close(new_prefix, STATE.compute_tree_prefix_source(previous[order], sampled[order], 4))
        for actual, original in zip((parents, nodes, depths, previous, sampled), before):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        return old, new

    def test_actual_conv_consumer_all_widths_and_reordered_requests(self):
        for rows in (1, 4, 8):
            for width in (16, 25, 33, 49):
                with self.subTest(rows=rows, width=width):
                    widths = [width] * rows
                    self.compare(*self.layout(widths), widths, order=list(reversed(range(rows))))

    def test_partial_rows_chain_rows_and_nonidentity_spec_selection(self):
        widths = [16, 25, 33, 49]
        tables = self.layout(widths, chain_rows=(1, 3))
        self.compare(*tables, widths, order=[3, 0, 1])
        self.compare(*tables, widths, order=[2, 0])
        self.compare(*self.layout([1, 7, 16, 25], chain_rows=(0,)), [1, 7, 16, 25], order=[2, 0, 3, 1])

    def test_same_buffers_wide_small_wide_and_no_stale_rows(self):
        builder = CPUBuilder()
        buffers = self.layout([49] * 4)
        for widths in ([49] * 4, [16] * 4, [25, 16, 33, 16], [49] * 4):
            current = self.layout(widths, chain_rows=(1,))
            for target, source in zip(buffers, current):
                target.copy_(source)
            self.compare(*buffers, widths, order=[2, 0, 3, 1], builder=builder)

    def test_consumed_bad_depth_is_detected_not_hidden_as_padding(self):
        parents, nodes, depths = self.layout([16] * 4)
        depths[3, 0] = 0  # Actual node 1 has depth 1, and is consumed.
        with self.assertRaises(AssertionError):
            self.compare(parents, nodes, depths, [16] * 4, order=[3, 0])

    def test_real_metadata_forwarding_and_unsupported_fallback(self):
        parents, nodes, depths = self.layout([16, 25])
        metadata = METADATA(tree_parents=parents, tree_num_nodes=nodes, tree_depths=depths)
        builder = CPUBuilder()
        actual = metadata.get_extra_attn_kwargs(builder, 2)
        torch.testing.assert_close(actual["tree_depths"], depths)
        torch.testing.assert_close(actual["tree_parents"], parents)
        for value in (None, object(), depths.float(), depths[:, :-1], torch.empty_like(depths, device="meta")):
            metadata.tree_depths = value
            self.assertNotIn("tree_depths", metadata.get_extra_attn_kwargs(builder, 2))
        metadata.tree_depths = depths
        builder.use_full_cuda_graph = True
        self.assertNotIn("tree_depths", metadata.get_extra_attn_kwargs(builder, 4))
        builder.use_full_cuda_graph = False
        builder.vllm_config.model_config.enforce_eager = False
        self.assertNotIn("tree_depths", metadata.get_extra_attn_kwargs(builder, 2))
        self.assertEqual(metadata.get_extra_attn_kwargs(object(), 2), {"native_marker": 2})

    def test_actual_build_requalifies_each_call_and_rejects_unknown_context(self):
        parents, _, depths = self.layout([16] * 4)
        builder = CPUBuilder()
        base = dict(
            torch=torch,
            self=builder,
            runtime_batch=True,
            tree_parents=parents,
            tree_depths=depths,
            m=SimpleNamespace(num_reqs=4, for_cudagraph_capture=False, seq_lens_host_exact=True, pcp_context=None),
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=4,
            num_actual_reqs=4,
            graph_request_count=4,
        )
        context = dict(base, conv_tree_depths=None)
        exec(QUALIFY_CODE, context)
        self.assertIs(context["conv_tree_depths"], depths)
        changes = (
            lambda c: c.update(runtime_batch=False),
            lambda c: setattr(c["self"], "use_full_cuda_graph", True),
            lambda c: setattr(c["self"].vllm_config.model_config, "enforce_eager", False),
            lambda c: setattr(c["self"].speculative_config, "enable_adaptive_verification", True),
            lambda c: setattr(c["m"], "for_cudagraph_capture", True),
            lambda c: setattr(c["m"], "seq_lens_host_exact", False),
            lambda c: setattr(c["m"], "pcp_context", object()),
            lambda c: setattr(c["self"].vllm_config.parallel_config, "decode_context_parallel_size", 2),
            lambda c: c.update(num_prefills=1),
            lambda c: c.update(num_decodes=1),
            lambda c: c.update(graph_request_count=8),
            lambda c: c.update(tree_depths=None),
            lambda c: c.update(tree_depths=depths.float()),
            lambda c: c.update(tree_depths=depths[:, :-1]),
            lambda c: c.update(tree_depths=torch.empty_like(depths, device="meta")),
        )
        for change in changes:
            with self.subTest(change=change):
                # Mutable per-call descriptors must not retain a prior decision.
                context = dict(base, self=CPUBuilder(), m=SimpleNamespace(**vars(base["m"])), conv_tree_depths=None)
                change(context)
                exec(QUALIFY_CODE, context)
                self.assertIsNone(context["conv_tree_depths"])

    def test_actual_host_build_forwards_depths_without_changing_other_arguments(self):
        calls = []

        class Base:
            def build(self, *args, **kwargs):
                calls.append((args, kwargs))
                return SimpleNamespace(spec_decode_metadata=None)

        host_build = next(n for n in HOST.body if isinstance(n, ast.FunctionDef) and n.name == "build")
        node = ast.ClassDef(
            name="Host", bases=[ast.Name(id="Base", ctx=ast.Load())], keywords=[], body=[host_build], decorator_list=[]
        )
        host = load([node], SOURCE, Base=Base)["Host"]()
        host._ensure_conv_index_buffers = host._ensure_conv_output_buffer = lambda: None
        host._full_tree_metadata = None
        marker, depths = object(), self.layout([16])[2]
        result = host.build(1, marker, num_actual_reqs=1, tree_depths=depths)
        self.assertEqual(calls[0][0], (1, marker))
        self.assertIs(calls[0][1]["tree_depths"], depths)
        self.assertEqual(calls[0][1]["num_actual_reqs"], 1)
        self.assertIsNone(result.pcp_context)

    def test_production_threads_current_depths_without_device_readback_or_math_change(self):
        self.assertIn("tree_depths=conv_tree_depths", ast.unparse(METHODS["build"]))
        current = ast.unparse(QUALIFY)
        for forbidden in (".item(", ".cpu(", ".tolist(", "amtb", "self.conv_tree_depths"):
            self.assertNotIn(forbidden, current.lower())
        runner = (ROOT / "vllm_ascend/worker/v2/model_runner.py").read_text()
        self.assertIn("input_batch.tree_depths = tree_depths[idx_mapping]", runner)
        self.assertIn("input_batch.tree_parents = self.req_states.tree_parents[idx_mapping]", runner)
        self.assertIn("tree_depths=input_batch.tree_depths", ast.unparse(MODEL))


if __name__ == "__main__":
    unittest.main()
