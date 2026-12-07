# SPDX-License-Identifier: Apache-2.0
"""Exercise the ordinary GDN dtype and metadata route without loading the SDK."""

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace


class Tensor:
    def __init__(self, shape, dtype="bf16", values=None, strides=None):
        self.shape, self.dtype, self.values = tuple(shape), dtype, values
        self.ndim = len(shape)
        self._strides = strides

    def numel(self):
        return math.prod(self.shape)

    def stride(self, dim):
        return self._strides[dim] if self._strides else math.prod(self.shape[dim % self.ndim + 1 :])

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(dim, 1)
        return Tensor(shape, self.dtype, self.values)

    def squeeze(self, dim):
        shape = list(self.shape)
        if shape[dim] == 1:
            shape.pop(dim)
        return Tensor(shape, self.dtype, self.values)

    def contiguous(self):
        return self

    def __getitem__(self, key):
        values = self.values[key]
        return Tensor((len(values),), self.dtype, values)


class TestOrdinaryRoute(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/gdn.py"
        tree = ast.parse(source.read_text())
        function = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_ordinary_recurrent_gdn"
        )
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        self.module = SimpleNamespace(**namespace)
        self.namespace = namespace
        self.module.torch = SimpleNamespace(bfloat16="bf16")
        self.calls = []

        def native(*args, **kwargs):
            self.calls.append(("native", args, kwargs))
            return "native-result"

        def fallback(**kwargs):
            self.calls.append(("fallback", (), kwargs))
            return Tensor(kwargs["v"].shape), kwargs["initial_state"]

        self.namespace.update(
            torch=SimpleNamespace(bfloat16="bf16"),
            recurrent_gated_delta_rule=native,
            fused_recurrent_gated_delta_rule=fallback,
        )

    def inputs(self, count=1, state_dtype="fp32", beta_dtype="bf16"):
        args = (
            Tensor((count, 8, 128)),
            Tensor((count, 8, 128)),
            Tensor((count, 24, 128)),
            Tensor((869, 24, 128, 128), state_dtype),
        )
        kwargs = dict(
            g=Tensor((count, 24), "fp32"),
            beta=Tensor((count, 24), beta_dtype),
            scale=128**-0.5,
            actual_seq_lengths=Tensor((count + 1,), "int32", [0] + [1] * count),
            ssm_state_indices=Tensor((count,), "int32", list(range(1, count + 1)), strides=(4,)),
            query_start_loc=Tensor((count + 4,), "int32", list(range(count + 1)) + [778, 1554, 1899]),
            num_decodes=count,
        )
        return args, kwargs

    def test_legal_native_preserves_original_call(self):
        args, kwargs = self.inputs(state_dtype="bf16")
        self.assertEqual(self.module._ordinary_recurrent_gdn(*args, **kwargs), "native-result")
        name, actual_args, actual_kwargs = self.calls[0]
        self.assertEqual(name, "native")
        self.assertEqual(actual_args, args)
        self.assertIs(actual_kwargs["actual_seq_lengths"], kwargs["actual_seq_lengths"])
        self.assertNotIn("query_start_loc", actual_kwargs)
        self.assertNotIn("num_decodes", actual_kwargs)

    def test_fp32_state_kept_and_never_calls_native(self):
        args, kwargs = self.inputs()
        output = self.module._ordinary_recurrent_gdn(*args, **kwargs)
        self.assertEqual(output.shape, args[2].shape)
        self.assertEqual([c[0] for c in self.calls], ["fallback"])
        call = self.calls[0][2]
        self.assertIs(call["initial_state"], args[3])
        self.assertEqual(call["initial_state"].dtype, "fp32")
        self.assertIs(call["ssm_state_indices"], kwargs["ssm_state_indices"])
        self.assertTrue(call["inplace_final_state"])
        self.assertIsNone(call["num_accepted_tokens"])
        self.assertFalse(call["use_qk_l2norm_in_kernel"])
        self.assertEqual(call["scale"], kwargs["scale"])

    def test_mixed_prefill_tail_is_excluded_from_cumulative_boundaries(self):
        args, kwargs = self.inputs()
        self.module._ordinary_recurrent_gdn(*args, **kwargs)
        call = self.calls[0][2]
        self.assertEqual(call["cu_seqlens"].values, [0, 1])
        self.assertEqual(call["q"].shape, (1, 1, 8, 128))

    def test_pure_decode_preserves_prefix_sums_not_lengths(self):
        args, kwargs = self.inputs(count=3)
        self.module._ordinary_recurrent_gdn(*args, **kwargs)
        call = self.calls[0][2]
        self.assertEqual(call["cu_seqlens"].values, [0, 1, 2, 3])
        self.assertNotEqual(call["cu_seqlens"].values, kwargs["actual_seq_lengths"].values)
        self.assertEqual(call["v"].shape, (1, 3, 24, 128))

    def test_non_bf16_beta_routes_without_a_dtype_cast(self):
        args, kwargs = self.inputs(state_dtype="bf16", beta_dtype="fp32")
        self.module._ordinary_recurrent_gdn(*args, **kwargs)
        self.assertEqual(self.calls[0][0], "fallback")
        self.assertEqual(self.calls[0][2]["beta"].dtype, "fp32")

    def test_nonordinary_token_shape_fails_before_execution(self):
        args, kwargs = self.inputs()
        kwargs["num_decodes"] = 2
        with self.assertRaisesRegex(ValueError, "one token"):
            self.module._ordinary_recurrent_gdn(*args, **kwargs)
        self.assertEqual(self.calls, [])

    def test_wrong_owner_or_boundaries_fail_before_execution(self):
        for key, value in (
            ("ssm_state_indices", Tensor((1, 1), "int32", [1])),
            ("ssm_state_indices", Tensor((2,), "int32", [1, 2])),
            ("query_start_loc", Tensor((1,), "int32", [0])),
        ):
            args, kwargs = self.inputs()
            kwargs[key] = value
            with self.assertRaises(ValueError):
                self.module._ordinary_recurrent_gdn(*args, **kwargs)
            self.assertEqual(self.calls, [])

    def test_padded_owner_page_stride_is_preserved(self):
        args, kwargs = self.inputs()
        state = Tensor((869, 24, 128, 128), "fp32", strides=(500000, 16384, 128, 1))
        args = (*args[:3], state)
        self.module._ordinary_recurrent_gdn(*args, **kwargs)
        self.assertIs(self.calls[0][2]["initial_state"], state)
        self.assertEqual(self.calls[0][2]["initial_state"].stride(0), 500000)

    def test_unknown_inner_state_layout_is_rejected(self):
        args, kwargs = self.inputs()
        args = (
            *args[:3],
            Tensor((869, 24, 128, 128), "fp32", strides=(393216, 16384, 1, 128)),
        )
        with self.assertRaisesRegex(ValueError, "state pages"):
            self.module._ordinary_recurrent_gdn(*args, **kwargs)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
