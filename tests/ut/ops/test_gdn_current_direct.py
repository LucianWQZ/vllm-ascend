# SPDX-License-Identifier: Apache-2.0
"""CPU replay of the actual packing/metadata consumers, without SDK imports."""

import ast
import importlib.util
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/gdn_attn_builder.py"
TREE = ast.parse(SOURCE.read_text())
BUILDER = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "AscendGDNAttentionMetadataBuilder")
METHODS = {n.name: n for n in BUILDER.body if isinstance(n, ast.FunctionDef)}
STATE_NAME = "vllm_ascend.worker.v2.spec_decode.tree.state_rollback"
SPEC = importlib.util.spec_from_file_location(
    "_gdn_current_state_cpu", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/state_rollback.py"
)
STATE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STATE
SPEC.loader.exec_module(STATE)


def load_consumers():
    names = {
        "_pack_tree_rows_to_tokens",
        "_build_actual_seq_lengths",
        "GDNSpecCausalConv1dMetadata",
        "GDNSpecDecodeMetadata",
    }
    nodes = [n for n in TREE.body if getattr(n, "name", None) in names]
    nodes += [
        METHODS[n]
        for n in ("_build_tree_verify_plan", "_build_tree_init_state_indices", "_attach_spec_decode_metadata")
    ]
    namespace = dict(torch=torch, np=np, dataclass=dataclass, NULL_BLOCK_ID=0)
    namespace["get_current_hardware_profile"] = lambda: SimpleNamespace(
        gdn_fixed_spec_recurrent_fallback_min_query_len=None
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(SOURCE), "exec"),
        namespace,
    )
    return namespace


CONSUMERS = load_consumers()
# Execute the real post-init packing block, including its eligibility guard.
PACK = next(
    n
    for n in ast.walk(METHODS["build"])
    if isinstance(n, ast.If)
    and any(isinstance(x, ast.Name) and x.id == "packed_spec_row_widths_cpu" for x in ast.walk(n))
    and isinstance(n.test, ast.BoolOp)
    and ast.unparse(n.test).startswith("spec_init_state_indices is not None")
)
PACK_CODE = compile(ast.fix_missing_locations(ast.Module(body=[PACK], type_ignores=[])), str(SOURCE), "exec")


class CurrentDirectTests(unittest.TestCase):
    def setUp(self):
        self.old_state_module = sys.modules.get(STATE_NAME)
        sys.modules[STATE_NAME] = STATE

    def tearDown(self):
        if self.old_state_module is None:
            sys.modules.pop(STATE_NAME, None)
        else:
            sys.modules[STATE_NAME] = self.old_state_module

    def step(self, widths, *, slots=49, cursors=None, changes=None, builder=None):
        rows = len(widths)
        builder = builder or SimpleNamespace(
            spec_tree_slots=slots,
            spec_conv_window_rows=torch.empty(1),
            use_full_cuda_graph=False,
            speculative_config=SimpleNamespace(enable_adaptive_verification=False),
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=True),
                parallel_config=SimpleNamespace(
                    pipeline_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=1
                ),
            ),
            _USE_COMMON_KERNEL_METADATA=True,
            spec_actual_seq_lengths=torch.empty(rows + 1, dtype=torch.int32),
            spec_verify_plan_buffers=STATE.allocate_tree_verify_plan_buffers(slots, rows, torch.device("cpu")),
            _spec_verify_plan_views=None,
        )
        for name in ("_build_tree_verify_plan", "_build_tree_init_state_indices"):
            setattr(builder, name, types.MethodType(CONSUMERS[name], builder))
        current = torch.tensor(widths, dtype=torch.int32)
        qsl = torch.cat((torch.zeros(1, dtype=torch.int32), current.cumsum(0).to(torch.int32)))
        physical = torch.arange(rows * slots, dtype=torch.int32).reshape(rows, slots) + 7
        parents = torch.tensor([[(j - 1) // 2 for j in range(1, slots)]] * rows, dtype=torch.int32)
        cursors = torch.tensor(cursors or [1] * rows, dtype=torch.int32)
        init = builder._build_tree_init_state_indices(
            physical, cursors, current, torch.ones(rows, dtype=torch.bool), parents, current - 1, torch.arange(rows)
        )
        context = dict(
            CONSUMERS,
            self=builder,
            spec_init_state_indices=init,
            spec_state_indices_tensor=physical,
            spec_row_widths=current,
            query_start_loc_cpu=qsl,
            packed_spec_row_widths_cpu=None,
            runtime_batch=True,
            m=SimpleNamespace(num_reqs=rows, for_cudagraph_capture=False, seq_lens_host_exact=True, pcp_context=None),
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=rows,
            num_actual_reqs=rows,
            graph_request_count=rows,
        )
        if changes:
            changes(builder, context)
        exec(PACK_CODE, context)
        packed = context["spec_state_indices_tensor"]
        metadata = SimpleNamespace(
            spec_sequence_masks=torch.ones(rows, dtype=torch.bool),
            spec_query_start_loc=qsl,
            spec_state_indices_tensor=packed,
            num_accepted_tokens=cursors,
            num_spec_decodes=rows,
            num_prefills=context["num_prefills"],
            num_decodes=context["num_decodes"],
            num_actual_tokens=sum(widths),
        )
        CONSUMERS["_attach_spec_decode_metadata"](
            builder,
            metadata,
            init_state_indices=init,
            conv_window_rows=torch.empty(1),
            packed_row_widths_cpu=context["packed_spec_row_widths_cpu"],
        )
        return metadata, physical, context

    def test_uniform_current16_direct_and_previous_wide_cursor(self):
        for rows in (1, 4, 8):
            with self.subTest(rows=rows):
                cursors = ([33, 49] * rows)[:rows]
                metadata, physical, _ = self.step([16] * rows, cursors=cursors)
                spec = metadata.spec_decode_metadata
                self.assertIsNone(spec.verify_plan)
                torch.testing.assert_close(spec.actual_seq_lengths, torch.tensor([0] + [16] * rows, dtype=torch.int32))
                for row, cursor in enumerate(cursors):
                    self.assertEqual(spec.init_state_indices.reshape(-1)[row * 16], physical[row, cursor - 1])
                    torch.testing.assert_close(
                        metadata.spec_state_indices_tensor.reshape(-1)[row * 16 : (row + 1) * 16], physical[row, :16]
                    )

    def test_native_physical16_unchanged_without_new_qualification(self):
        metadata, _, _ = self.step([16], slots=16, changes=lambda _, c: c.update(runtime_batch=False))
        self.assertIsNone(metadata.spec_decode_metadata.verify_plan)

    def test_current25_33_49_mixed_and_truncated_keep_indexed(self):
        for widths in ([25] * 4, [33] * 4, [49], [16, 15], [15, 15], [16, 25]):
            with self.subTest(widths=widths):
                metadata, _, _ = self.step(widths)
                self.assertIsNotNone(metadata.spec_decode_metadata.verify_plan)

    def test_context_exclusions_retain_old_plan(self):
        changes = (
            lambda b, c: setattr(b, "use_full_cuda_graph", True),
            lambda b, c: setattr(b.vllm_config.model_config, "enforce_eager", False),
            lambda b, c: setattr(b.speculative_config, "enable_adaptive_verification", True),
            lambda b, c: setattr(c["m"], "for_cudagraph_capture", True),
            lambda b, c: setattr(c["m"], "seq_lens_host_exact", False),
            lambda b, c: setattr(c["m"], "pcp_context", object()),
            lambda b, c: setattr(b.vllm_config.parallel_config, "decode_context_parallel_size", 2),
            lambda b, c: c.update(graph_request_count=3),
            lambda b, c: c.update(num_prefills=1),
            lambda b, c: c.update(num_decodes=1),
            lambda b, c: c.update(runtime_batch=False),
            lambda b, c: c.update(query_start_loc_cpu=c["query_start_loc_cpu"] + 1),
        )
        for change in changes:
            with self.subTest(change=change):
                metadata, _, context = self.step([16, 16], changes=change)
                self.assertIsNone(context["packed_spec_row_widths_cpu"])
                self.assertIsNotNone(metadata.spec_decode_metadata.verify_plan)

    def test_each_step_requalifies_without_sticky_flag(self):
        builder, plans = None, []
        for width in (33, 16, 25, 16, 33):
            metadata, _, context = self.step([width] * 4, builder=builder)
            builder = context["self"]
            plans.append(metadata.spec_decode_metadata.verify_plan)
        self.assertEqual([p is None for p in plans], [False, True, False, True, False])

    def test_missing_malformed_device_and_zero_width_qualification_keep_plan(self):
        metadata, _, context = self.step([16, 16])
        builder = context["self"]
        packed = metadata.spec_state_indices_tensor
        init = metadata.spec_decode_metadata.init_state_indices
        for proof in (None, torch.tensor([16.0, 16.0]), torch.tensor([16]), torch.empty(2, device="meta")):
            with self.subTest(proof=proof):
                self.assertIsNotNone(
                    builder._build_tree_verify_plan(
                        torch.tensor([16, 16]), packed, init, 32, packed_row_widths_cpu=proof
                    )
                )
        self.assertIsNotNone(
            builder._build_tree_verify_plan(
                torch.tensor([16, 0]), packed, init, 16, packed_row_widths_cpu=torch.tensor([16, 0])
            )
        )

    def test_invalid_previous_cursor_still_fails_before_packing(self):
        with self.assertRaises(RuntimeError):
            self.step([16], cursors=[50])

    def test_no_spec_or_missing_init_keeps_original_metadata_route(self):
        metadata, _, context = self.step([16])
        metadata.spec_sequence_masks = None
        CONSUMERS["_attach_spec_decode_metadata"](context["self"], metadata)
        self.assertIsNone(metadata.spec_decode_metadata)
        self.assertIsNone(context["self"]._build_tree_verify_plan(torch.tensor([16]), torch.zeros((1, 49)), None, 16))

    def test_build_threads_only_the_local_packed_cpu_widths(self):
        source = ast.unparse(METHODS["build"])
        self.assertIn("packed_spec_row_widths_cpu: torch.Tensor | None = None", source)
        self.assertIn("packed_row_widths_cpu=packed_spec_row_widths_cpu", source)
        self.assertNotIn("self.packed_spec_row_widths_cpu", source)
        attach = ast.unparse(METHODS["_attach_spec_decode_metadata"])
        self.assertIn("shared_gdn_tree, packed_row_widths_cpu", attach)
        changed = ast.unparse(PACK)
        self.assertNotIn(".item(", changed)
        self.assertNotIn(".cpu(", changed)
        self.assertNotIn("amtb", changed.lower())


if __name__ == "__main__":
    unittest.main()
