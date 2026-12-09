# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project
"""SDK-free replay of the actual FIA argument packing, not attention math.

Run directly with python -I -S -B to avoid importing a device plugin. Device
numerical equivalence still needs a separate same-input NPU comparison.
"""

import ast
import copy
import itertools
import math
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_v1.py"


class View:
    """CPU-only strided view fixture; values identify source storage offsets."""

    def __init__(self, shape, tag="q", strides=None, offset=0, values=None):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self._strides = strides or tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        self.offset = offset
        self.tag = tag
        self.storage = values
        self.dtype = "bf16"
        self.device = "device-fixture"

    def stride(self):
        return self._strides

    def data_ptr(self):
        return self.tag, self.offset

    def is_contiguous(self):
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self._strides)):
            if size > 1 and stride != expected:
                return False
            expected *= size
        return True

    def values(self):
        result = []
        for coords in itertools.product(*(range(size) for size in self.shape)):
            index = self.offset + sum(i * stride for i, stride in zip(coords, self._strides))
            result.append(self.storage[index] if self.storage is not None else (self.tag, index))
        return result

    def __getitem__(self, indices):
        if not isinstance(indices, tuple):
            indices = (indices,)
        shape, strides, offset, axis = [], [], self.offset, 0
        for index in indices:
            if index is None:
                shape.append(1)
                strides.append(0)
                continue
            size, stride = self.shape[axis], self._strides[axis]
            axis += 1
            if isinstance(index, int):
                if not 0 <= index < size:
                    raise IndexError(index)
                offset += index * stride
            else:
                start, stop, step = index.indices(size)
                shape.append(len(range(start, stop, step)))
                strides.append(stride * step)
                offset += start * stride
        shape.extend(self.shape[axis:])
        strides.extend(self._strides[axis:])
        result = View(shape, self.tag, tuple(strides), offset, self.storage)
        result.dtype, result.device = self.dtype, self.device
        return result

    def view(self, *shape):
        assert self.is_contiguous() and math.prod(shape) == math.prod(self.shape)
        return View(shape, self.tag, offset=self.offset, values=self.storage)

    def flatten(self, start, end):
        return self.view(*self.shape[:start], math.prod(self.shape[start : end + 1]), *self.shape[end + 1 :])


def concatenate(rows, dim):
    assert dim == 0 and rows
    values = [value for row in rows for value in row.values()]
    return View((sum(row.shape[0] for row in rows), *rows[0].shape[1:]), values=values)


def load_methods(context):
    """Compile only real methods, replacing the hardware call with a spy."""
    tree = ast.parse(SOURCE.read_text())
    owner = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendAttentionBackendImpl"
    )
    names = {"_tree_fia_bsnd_shape", "_bsnd_tree_attn_mask", "_tree_fia_current_bsnd_shape", "_forward_tree_decode_fia"}
    methods = [copy.deepcopy(node) for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(methods) == len(names)
    widths = [
        copy.deepcopy(node)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_AMTB_UNIFORM_TREE_QUERY_WIDTHS" for target in node.targets
        )
    ]
    assert len(widths) == 1
    native = copy.deepcopy(next(node for node in methods if node.name == "_forward_tree_decode_fia"))
    insertion = ast.parse(
        "if shape is None:\n"
        "    shape = self._tree_fia_current_bsnd_shape(query, attn_metadata, num_tokens, num_decodes)"
    ).body[0]
    selected = [node for node in native.body if ast.dump(node) == ast.dump(insertion)]
    assert len(selected) == 1
    native.body.remove(selected[0])
    native.name = "native_forward"
    owner.bases, owner.keywords, owner.decorator_list, owner.body = [], [], [], methods
    program = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *widths,
            owner,
            native,
        ],
        type_ignores=[],
    )
    namespace = {
        "torch": SimpleNamespace(Tensor=View, cat=concatenate),
        "torch_npu": SimpleNamespace(npu_fused_infer_attention_score=context.fia),
        "get_tree_spec_config": lambda: context.config,
        "tree_verify_shape": lambda tokens: (tokens // 49, 49) if tokens > 0 and tokens % 49 == 0 else None,
        "AttentionMaskBuilder": lambda device: context.builder,
        "_EXTRA_CTX": context.extra,
    }
    exec(compile(ast.fix_missing_locations(program), str(SOURCE), "exec"), namespace)
    impl = namespace["AscendAttentionBackendImpl"]()
    impl.num_heads, impl.head_size, impl.num_kv_heads, impl.scale = 2, 4, 1, 0.125
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True), speculative_config=SimpleNamespace(enforce_eager=True)
    )
    return impl, types.MethodType(namespace["native_forward"], impl)


class Fixture:
    def __init__(self, rows=4, width=16):
        self.config = SimpleNamespace(amtb="ON", amtb_profile="finite8_15_32_v1", budget=48)
        self.extra = SimpleNamespace(capturing=False, is_draft_model=False)
        self.calls = []
        self.builder = SimpleNamespace(_tree_attn_mask=View((8, 1, 49, 17), "mask"))
        self.builder.as_bsnd_fia_mask = lambda batch, q: self.builder._tree_attn_mask[:batch, 0, :q]
        self.impl, self.native = load_methods(self)
        self.query = View((rows * width, 2, 4))
        # Deliberately shared read-only pages across requests; no remapping.
        self.table = View((rows, 3), "bt", values=[2, 0, 2] * rows)
        self.key, self.value = View((7, 2, 4), "k"), View((7, 2, 4), "v")
        self.lengths = [10 + index for index in range(rows)]
        self.metadata = SimpleNamespace(
            num_prefills=0,
            num_decodes=rows,
            num_actual_tokens=rows * width,
            actual_seq_lengths_q=[(index + 1) * width for index in range(rows)],
            attn_mask=self.builder._tree_attn_mask,
        )
        self.rows, self.width = rows, width

    def fia(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["query"], None

    def run(self, native=False):
        self.calls.clear()
        method = self.native if native else self.impl._forward_tree_decode_fia
        result = method(
            self.query,
            self.key,
            self.value,
            128,
            self.table,
            self.metadata,
            self.lengths,
            self.query.shape[0],
            self.rows,
        )
        return result.values(), list(self.calls)


def unpack(calls):
    rows = []
    for call in calls:
        for row in range(call["query"].shape[0]):
            rows.append(
                (
                    call["query"][row].values(),
                    call["block_table"][row].values(),
                    call["atten_mask"][row].values(),
                    call["actual_seq_lengths"][row],
                    call["actual_seq_lengths_kv"][row],
                    {
                        key: value
                        for key, value in call.items()
                        if key
                        not in {"query", "block_table", "atten_mask", "actual_seq_lengths", "actual_seq_lengths_kv"}
                    },
                )
            )
    return rows


class TestCurrentTreeFia(unittest.TestCase):
    def assert_original(self, fixture):
        native_result, native_calls = fixture.run(native=True)
        result, calls = fixture.run()
        self.assertEqual(result, native_result)
        self.assertEqual(unpack(calls), unpack(native_calls))
        self.assertEqual(len(calls), len(native_calls))

    def test_uniform_rows_have_identical_per_request_arguments(self):
        for rows, width, profile in itertools.product(
            (1, 2, 4, 8), (16, 25, 33), ("finite8_15_32_v1", "continuous_v2")
        ):
            with self.subTest(rows=rows, width=width, profile=profile):
                fixture = Fixture(rows, width)
                fixture.config.amtb_profile = profile
                native_result, native_calls = fixture.run(native=True)
                result, calls = fixture.run()
                self.assertEqual(result, native_result)
                self.assertEqual(unpack(calls), unpack(native_calls))
                self.assertEqual(len(native_calls), rows)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["query"].shape, (rows, width, 2, 4))

    def test_uniform25_rejects_prefill_and_inexact_host_lengths(self):
        for field, value in (
            ("num_prefills", 1),
            ("num_decodes", 3),
            ("num_actual_tokens", 99),
            ("actual_seq_lengths_q", [25, 50, 75, 99]),
        ):
            with self.subTest(field=field):
                fixture = Fixture(4, 25)
                fixture.config.amtb_profile = "continuous_v2"
                setattr(fixture.metadata, field, value)
                self.assertIsNone(fixture.impl._tree_fia_current_bsnd_shape(fixture.query, fixture.metadata, 100, 4))

    def test_pending15_and24_keeps_independent_per_request_calls(self):
        fixture = Fixture(2, 25)
        fixture.config.amtb_profile = "continuous_v2"
        fixture.query = View((41, 2, 4))
        fixture.metadata.num_actual_tokens = 41
        fixture.metadata.actual_seq_lengths_q = [16, 41]
        self.assert_original(fixture)
        _, calls = fixture.run()
        self.assertEqual([call["query"].shape[1] for call in calls], [16, 25])

    def test_physical_width_fastpath_precedes_new_selector(self):
        fixture = Fixture(4, 49)
        fixture.impl._tree_fia_current_bsnd_shape = lambda *args: self.fail("native path reached selector")
        self.assert_original(fixture)

    def test_off_unprofiled_capture_draft_and_non_eager_use_original(self):
        for change in (
            "off",
            "no_config",
            "no_profile",
            "unknown_profile",
            "capacity",
            "capture",
            "draft",
            "target_graph",
            "draft_graph",
        ):
            with self.subTest(change=change):
                fixture = Fixture()
                if change == "off":
                    fixture.config.amtb = "OFF"
                elif change == "no_config":
                    fixture.config = None
                elif change == "no_profile":
                    fixture.config.amtb_profile = None
                elif change == "unknown_profile":
                    fixture.config.amtb_profile = "unregistered"
                elif change == "capacity":
                    fixture.config.budget = 32
                elif change == "capture":
                    fixture.extra.capturing = True
                elif change == "draft":
                    fixture.extra.is_draft_model = True
                elif change == "target_graph":
                    fixture.impl.vllm_config.model_config.enforce_eager = False
                else:
                    fixture.impl.vllm_config.speculative_config.enforce_eager = False
                self.assert_original(fixture)

    def test_host_layout_unknown_ragged_padded_or_truncated_rejects(self):
        class NoDeviceRead:
            def __iter__(self):
                raise AssertionError("device boundary read")

            def tolist(self):
                raise AssertionError("device boundary read")

        changes = {
            "tensor_boundaries": ("actual_seq_lengths_q", NoDeviceRead()),
            "bool_boundary": ("actual_seq_lengths_q", [True, 32, 48, 64]),
            "extra_boundary": ("actual_seq_lengths_q", [16, 32, 48, 64, 80]),
            "ragged": ("actual_seq_lengths_q", [15, 32, 48, 64]),
            "reordered": ("actual_seq_lengths_q", [16, 48, 32, 64]),
            "truncated": ("actual_seq_lengths_q", [16, 32, 48, 63]),
            "prefill": ("num_prefills", 1),
            "decode_count": ("num_decodes", 3),
            "padding": ("num_actual_tokens", 63),
        }
        for name, (field, value) in changes.items():
            with self.subTest(change=name):
                fixture = Fixture()
                setattr(fixture.metadata, field, value)
                self.assertIsNone(fixture.impl._tree_fia_current_bsnd_shape(fixture.query, fixture.metadata, 64, 4))
        for width in (1, 15, 17, 24, 26, 32):
            self.assert_original(Fixture(4, width))
        fixture = Fixture()
        for tokens, rows in ((True, 4), (64, True), (0, 0), (144, 9)):
            self.assertIsNone(fixture.impl._tree_fia_current_bsnd_shape(fixture.query, fixture.metadata, tokens, rows))
        fixture.query = View((64, 2, 4), strides=(16, 4, 1))
        self.assertIsNone(fixture.impl._tree_fia_current_bsnd_shape(fixture.query, fixture.metadata, 64, 4))

    def test_resident_mask_identity_and_geometry_are_required(self):
        for change in ("missing", "owner", "offset", "strides", "dtype", "device", "rows", "q", "kv"):
            with self.subTest(change=change):
                fixture = Fixture()
                resident = fixture.builder._tree_attn_mask
                current = fixture.metadata.attn_mask
                if change == "missing":
                    fixture.builder._tree_attn_mask = None
                elif change == "owner":
                    current = View(resident.shape, "other")
                elif change == "offset":
                    current = View(resident.shape, "mask", offset=1)
                elif change == "strides":
                    current = View(resident.shape, "mask", strides=(900, 900, 17, 1))
                elif change == "dtype":
                    current = copy.copy(resident)
                    current.dtype = "other"
                elif change == "device":
                    current = copy.copy(resident)
                    current.device = "other"
                else:
                    shape = {"rows": (3, 1, 49, 17), "q": (8, 1, 15, 17), "kv": (8, 1, 49, 0)}[change]
                    fixture.builder._tree_attn_mask = View(shape, "mask")
                fixture.metadata.attn_mask = current
                self.assertIsNone(fixture.impl._tree_fia_current_bsnd_shape(fixture.query, fixture.metadata, 64, 4))
        fixture = Fixture()
        fixture.metadata.attn_mask = fixture.metadata.attn_mask[:4, :, :16]
        self.assertEqual(fixture.impl._tree_fia_current_bsnd_shape(fixture.query, fixture.metadata, 64, 4), (4, 16))
        _, calls = fixture.run()
        self.assertEqual(len(calls), 1)

    def test_selector_has_no_device_reads_or_mutation(self):
        tree = ast.parse(SOURCE.read_text())
        method = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_tree_fia_current_bsnd_shape"
        )
        calls = {
            node.func.attr
            for node in ast.walk(method)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertFalse(calls & {"tolist", "item", "cpu", "numpy", "synchronize", "copy_", "zero_"})
        self.assertFalse(
            any(
                isinstance(node, (ast.Assign, ast.AugAssign))
                and any(
                    isinstance(target, (ast.Attribute, ast.Subscript))
                    for target in getattr(node, "targets", [getattr(node, "target", None)])
                )
                for node in ast.walk(method)
            )
        )
        fixture = Fixture()
        before = repr(vars(fixture.metadata)), fixture.query.values(), fixture.metadata.attn_mask.values()
        fixture.run()
        self.assertEqual(
            before, (repr(vars(fixture.metadata)), fixture.query.values(), fixture.metadata.attn_mask.values())
        )


if __name__ == "__main__":
    unittest.main()
