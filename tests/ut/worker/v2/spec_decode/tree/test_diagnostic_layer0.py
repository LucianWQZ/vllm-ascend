# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small standard-library fixtures: importing this file never imports torch."""

import copy
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[6]
SOURCE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree/diagnostic_layer0.py"
SPEC = importlib.util.spec_from_file_location("layer0_diagnostic_under_test", SOURCE)
OBS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OBS)
sys.path.insert(0, str(ROOT / "benchmarks/amtb"))
READER_SPEC = importlib.util.spec_from_file_location(
    "layer0_reader_under_test", ROOT / "benchmarks/amtb/read_gsm_layer0.py"
)
READER = importlib.util.module_from_spec(READER_SPEC)
READER_SPEC.loader.exec_module(READER)
sys.path.pop(0)


class TinyTensor:
    clones = 0
    dtype = "float32"
    device = "cpu"
    _version = 0

    def __init__(self, values, shape):
        self.values, self.shape = list(values), tuple(shape)

    def __getitem__(self, item):
        stop = min(item.stop, self.shape[0])
        return TinyTensor(self.values[: stop * math.prod(self.shape[1:])], (stop, *self.shape[1:]))

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 4

    def stride(self):
        return tuple(math.prod(self.shape[index + 1 :]) for index in range(len(self.shape)))

    def data_ptr(self):
        return id(self.values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        type(self).clones += 1
        return TinyTensor(self.values, self.shape)


class Module:
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self, recurse=False):
        return []

    def named_buffers(self, recurse=False):
        return []


class Identity(Module):
    def forward(self, x):
        return TinyTensor(x.values, x.shape)


class GatedNorm(Module):
    def forward(self, x, z):
        return TinyTensor(x.values, x.shape)


class ResidualNorm(Module):
    def forward(self, x, residual):
        return x, residual


class ProjectionMethod:
    def apply(self, layer, x, bias=None):
        return TinyTensor(x.values, x.shape)


class RowProjection(Module):
    custom_op = bias = None
    input_is_parallel = reduce_results = return_bias = True
    skip_bias_add = False
    tp_size, tp_rank = 2, 0

    def __init__(self):
        self.quant_method = ProjectionMethod()
        self.weight = TinyTensor([1] * 16, (4, 4))

    def named_parameters(self, recurse=False):
        return [("weight", self.weight)]

    def forward(self, input_):
        output = self.quant_method.apply(self, input_, None)
        # Emulate a collective mutating its local GEMM input after apply returns.
        output.values[:] = [value * 2 for value in output.values]
        return output, None


class GDN(Module):
    prefix = "model.layers.0.linear_attn"

    def __init__(self):
        self.in_proj_qkvz, self.in_proj_ba = Identity(), Identity()
        self.norm, self.out_proj = GatedNorm(), RowProjection()

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):
        core_attn_out.values[:] = [value + 1 for value in mixed_qkv.values]

    def forward(self, x):
        qkv, ba = self.in_proj_qkvz(x), self.in_proj_ba(x)
        out = TinyTensor([0] * x.numel(), x.shape)
        self._forward_core(mixed_qkv=qkv, b=ba, a=ba, core_attn_out=out)
        flat = TinyTensor(out.values, (x.shape[0] * 2, 2))
        normalized = self.norm(flat, flat)
        return self.out_proj(TinyTensor(normalized.values, x.shape))[0]


class MLP(Module):
    def __init__(self):
        self.gate_up_proj, self.act_fn, self.down_proj = Identity(), Identity(), Identity()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Layer(Module):
    layer_type = "linear_attention"

    def __init__(self):
        self.input_layernorm, self.post_attention_layernorm = Identity(), ResidualNorm()
        self.linear_attn, self.mlp = GDN(), MLP()

    def forward(self, hidden_states, residual, positions):
        residual = hidden_states if residual is None else residual
        x = self.linear_attn(self.input_layernorm(hidden_states))
        x, residual = self.post_attention_layernorm(x, residual)
        return self.mlp(x), residual


class Trace:
    target_id = 2
    path = Path("not-written/target_commit.rank0.jsonl")

    def __init__(self):
        self.layer = Layer()
        pairs = [("model.layers.0", self.layer)]
        for name, value in vars(self.layer).items():
            pairs.append((f"model.layers.0.{name}", value))
            if name in ("linear_attn", "mlp"):
                pairs.extend((f"model.layers.0.{name}.{key}", item) for key, item in vars(value).items())
        self.runner = SimpleNamespace(
            model=SimpleNamespace(named_modules=lambda: pairs),
            compilation_config=SimpleNamespace(
                static_forward_context={self.layer.linear_attn.prefix: self.layer.linear_attn}
            ),
        )
        self.current = {"num_tokens": 49, "rows": [{"tree_verification": True, "computed_prefix_before": 81}]}
        self.saved, self.emitted = [], []

    def patch(self, owner, name, callback):
        original = getattr(owner, name)

        def wrapped(_owner, *args, **kwargs):
            return callback(original, *args, **kwargs)

        setattr(owner, name, MethodType(wrapped, owner))

    def emit(self, event, **kwargs):
        self.emitted.append((event, kwargs))


class TestLayer0Observation(unittest.TestCase):
    def setUp(self):
        TinyTensor.clones = 0
        self.trace = Trace()
        self.observer = OBS.Layer0Observation(self.trace, byte_limit=1 << 20)
        self.observer.install()
        self.fake_torch = SimpleNamespace(
            npu=SimpleNamespace(synchronize=lambda: None),
            save=lambda value, path: self.trace.saved.append(value),
        )
        self.x = TinyTensor(range(49 * 4), (49, 4))

    def run_layer(self):
        with (
            patch.dict(sys.modules, {"torch": self.fake_torch}),
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "exists", return_value=False),
        ):
            return self.trace.layer(hidden_states=self.x, residual=None, positions=TinyTensor(range(49), (49,)))

    def test_other_target_has_no_copies_or_torch_calls(self):
        self.trace.target_id = 1
        self.run_layer()
        self.assertEqual(TinyTensor.clones, 0)
        self.assertFalse(self.trace.saved)

    def test_actual_calls_kwargs_flat_heads_and_mutated_core_output_are_preserved(self):
        output = self.run_layer()
        snapshot = self.trace.saved[0]
        self.assertIs(output[1], self.x)
        self.assertEqual(snapshot["events"][0]["stage"], "input_norm")
        core = next(event for event in snapshot["events"] if event["stage"] == "gdn.core")
        self.assertNotIn("core_attn_out", core["inputs"])
        self.assertEqual(core["outputs"]["core_attn_out"]["values"].values[0], 1)
        norm = next(event for event in snapshot["events"] if event["stage"] == "gdn.gated_norm")
        self.assertEqual(norm["inputs"]["x"]["rows_per_query"], 2)
        self.assertEqual(norm["inputs"]["x"]["selected_shape"], (66, 2))
        self.x.values[0] = 999
        self.assertEqual(snapshot["layer0_entry"]["hidden_states"]["values"].values[0], 0)
        self.assertFalse(snapshot["operator_local_replay_qualified"])
        self.assertNotIn("torch", sys.modules)

    def test_cap_rejects_before_any_clone_and_unsafe_flat_layout_rejects(self):
        with self.assertRaisesRegex(ValueError, "before clone"):
            OBS.TokenCopies(49, 1).record(self.x)
        self.assertEqual(TinyTensor.clones, 0)
        with self.assertRaisesRegex(ValueError, "gated norm"):
            OBS.TokenCopies(49, 4096).record(TinyTensor(range(98), (98,)))

    def test_same_object_is_copied_again_after_inplace_mutation(self):
        copies = OBS.TokenCopies(49, 4096)
        before = copies.record(self.x)
        self.x.values[0] = -1
        after = copies.record((self.x, None))
        self.assertEqual(before["values"].values[0], 0)
        self.assertEqual(after[0]["values"].values[0], -1)

    def test_missing_real_core_call_is_not_qualified(self):
        self.trace.layer.linear_attn._forward_core = lambda **kwargs: None
        with self.assertRaisesRegex(ValueError, "Missing or repeated"):
            self.run_layer()

    def test_local_output_is_copied_before_inplace_collective_and_return_is_preserved(self):
        self.run_layer()
        snapshot = self.trace.saved[0]
        before = snapshot["out_proj_pre_tp"]
        after = next(event for event in snapshot["events"] if event["stage"] == "gdn.out_proj")
        self.assertEqual(before["output_parallel"]["values"].values[0], 1)
        self.assertEqual(after["outputs"][0]["values"].values[0], 2)
        self.assertTrue(before["input_is_current_module_operand"])
        self.assertTrue(before["copied_before_return_to_row_parallel_forward"])
        self.assertIsNone(self.observer.out_proj_operand)

    def test_foreign_input_identity_and_unsupported_native_route_fail_before_apply(self):
        owner = self.trace.layer.linear_attn.out_proj
        original = ProjectionMethod().apply
        self.observer.active = True
        self.observer.copies = OBS.TokenCopies(49, 4096)
        self.observer.out_proj_operand = self.x
        other = TinyTensor(self.x.values, self.x.shape)
        for candidate, bias in ((other, None), (self.x, 1)):
            with self.assertRaisesRegex(ValueError, "operand/instance"):
                self.observer.observe_out_proj_apply(owner, owner.quant_method, original, owner, candidate, bias)
        owner.reduce_results = False
        with self.assertRaisesRegex(ValueError, "native route"):
            self.observer.observe_out_proj_apply(owner, owner.quant_method, original, owner, self.x)
        self.assertEqual(TinyTensor.clones, 0)

    def test_parameter_version_change_during_call_rejects(self):
        parameter = SimpleNamespace(_version=0)
        owner = Identity()
        owner.named_parameters = lambda recurse=False: [("weight", parameter)]

        def mutate(x):
            parameter._version += 1
            return x

        self.observer.active = True
        self.observer.copies = OBS.TokenCopies(49, 4096)
        with (
            patch.dict(sys.modules, {"torch": self.fake_torch}),
            self.assertRaisesRegex(ValueError, "parameter changed"),
        ):
            self.observer.observe("input_norm", owner, mutate, self.x)


class TestLayer0Reader(unittest.TestCase):
    def observation(self):
        return {
            "target_id": 2,
            "common_queries": 33,
            "source_sha256": "same-source",
            "inventory": {
                key: {
                    "class": name,
                    "method": "forward",
                    "quant_method": "NoneType",
                    "custom_op": "NoneType",
                    "parameters": {},
                }
                for key, name in (("norm", "Norm"), ("projection", "Projection"))
            },
            "layer0_entry": {"hidden": 1},
            "layer0_exit": {"hidden": 1},
            "events": [
                {"stage": "norm", "call_index": 0, "inputs": {"x": 1}, "outputs": {"x": 1}},
                {"stage": "projection", "call_index": 1, "inputs": {"x": 1}, "outputs": {"x": 1}},
            ],
        }

    def test_first_equal_input_different_output_is_reported_without_replay_claim(self):
        a = self.observation()
        b = copy.deepcopy(a)
        b["events"][1]["outputs"]["x"] = 2
        result = READER.compare_observations(a, b)
        self.assertEqual(result["first_observed_difference"], {"stage": "projection", "part": "outputs"})
        self.assertTrue(result["first_boundary_same_common_inputs_different_outputs"]["is_first_observed_difference"])
        self.assertFalse(result["operator_local_replay_qualified"])

    def test_earlier_unobserved_input_difference_and_reordered_calls_fail_closed(self):
        a = self.observation()
        b = copy.deepcopy(a)
        b["events"][0]["inputs"]["x"] = 2
        b["events"][1]["outputs"]["x"] = 2
        result = READER.compare_observations(a, b)
        self.assertFalse(result["first_boundary_same_common_inputs_different_outputs"]["is_first_observed_difference"])
        b["events"].reverse()
        with self.assertRaisesRegex(ValueError, "sequence"):
            READER.compare_observations(a, b)

    def test_difference_after_all_observed_stages_is_an_exit_gap(self):
        a, b = self.observation(), self.observation()
        b["layer0_exit"]["hidden"] = 2
        result = READER.compare_observations(a, b)
        self.assertEqual(result["first_observed_difference"], {"stage": "layer0_exit", "part": "outputs"})
        self.assertIsNone(result["first_boundary_same_common_inputs_different_outputs"])

    @staticmethod
    def inputs(tokens):
        return {
            "num_tokens": tokens,
            "num_tokens_after_padding": tokens,
            "rows": [
                {
                    "tree_verification": True,
                    "computed_prefix_before": 81,
                    "query_start": 0,
                    "query_end": tokens,
                }
            ],
            "input_ids": list(range(100, 100 + tokens)),
            "positions": [81, *([82] * (tokens - 1))],
            "kv_cache_positions": list(range(81, 81 + tokens)),
            "tree": {
                "tokens": [list(range(101, 100 + tokens))],
                "parents": [[0] * (tokens - 1)],
                "depths": [[1] * (tokens - 1)],
                "visibility": [[[i == j for j in range(tokens - 1)] for i in range(tokens - 1)]],
            },
        }

    def test_common_query_ancestry_must_be_closed_in_the_full_actual_mask(self):
        a, b = self.inputs(49), self.inputs(33)
        self.assertTrue(READER.common_semantics(a, b))
        a["tree"]["visibility"][0][0][40] = True
        with self.assertRaisesRegex(ValueError, "closed ancestry"):
            READER.common_semantics(a, b)

    def test_pre_tp_reader_distinguishes_local_output_from_later_tp_path(self):
        pre = {
            "schema": "gsm-layer0-out-proj-pre-tp-v1",
            "call_count": 1,
            "input_is_current_module_operand": True,
            "quant_method_is_current_instance": True,
            "bias_is_none": True,
            "weight_values_not_copied": True,
            "copied_before_return_to_row_parallel_forward": True,
            "diagnostic_device_drain_before_clone": True,
            "input_reference": "gdn.out_proj.inputs.input_",
            "input_identity": {"shape": [49, 4]},
            "output_parallel": {"source_shape": [49, 4], "x": 1},
            "attributes": {"tp_size": 2},
            "quant_method_class": "Projection",
            "apply_source": "same-source",
        }
        a = {"target_actual_tokens": 49, "out_proj_pre_tp": pre}
        b = copy.deepcopy(a)
        stage = [{"stage": "gdn.out_proj", "inputs": {"all_equal": True}, "outputs": {"all_equal": False}}]
        result = READER.compare_out_proj_split(a, b, stage, None)
        self.assertEqual(result["first_difference_within_out_proj_path"], "tp_path_after_equal_local_projection_output")
        b["out_proj_pre_tp"]["output_parallel"]["x"] = 2
        result = READER.compare_out_proj_split(a, b, stage, None)
        self.assertEqual(result["first_difference_within_out_proj_path"], "local_projection_output_before_tp")
        stage[0]["inputs"]["all_equal"] = False
        self.assertEqual(
            READER.compare_out_proj_split(a, b, stage, None)["first_difference_within_out_proj_path"],
            "upstream_common_input_difference",
        )
        b["out_proj_pre_tp"]["copied_before_return_to_row_parallel_forward"] = False
        with self.assertRaisesRegex(ValueError, "Unqualified"):
            READER.compare_out_proj_split(a, b, stage, None)
        with self.assertRaisesRegex(ValueError, "missing"):
            READER.compare_out_proj_split(a, {"target_actual_tokens": 49}, stage, None)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU Torch is needed for M-RoPE view evidence")
class TestMropePositionsCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
            raise unittest.SkipTest("Require disabled device backend autoload for these CPU-only fixtures")
        import torch

        torch.set_num_threads(1)
        cls.torch = torch
        assert "torch_npu" not in sys.modules

    def rope(self):
        return SimpleNamespace(num_dims=3, positions=self.torch.arange(3 * 65, device="cpu").reshape(3, 65))

    def projection(self, tokens=49, limit=4096):
        torch = self.torch
        observer = OBS.Layer0Observation(Trace(), byte_limit=4096)
        observer.active = True
        observer.copies = OBS.TokenCopies(tokens, limit)
        observer.drain = lambda: None
        with torch.inference_mode():
            x = torch.arange(tokens * 4, dtype=torch.bfloat16, device="cpu").reshape(tokens, 4)
        quant = SimpleNamespace()
        owner = SimpleNamespace(
            quant_method=quant,
            custom_op=None,
            bias=None,
            input_is_parallel=True,
            reduce_results=True,
            return_bias=True,
            skip_bias_add=False,
            tp_size=2,
            tp_rank=0,
            weight=torch.ones(6, 4, dtype=torch.bfloat16, device="cpu"),
        )
        observer.out_proj_operand = x
        return observer, owner, quant, x

    def test_pre_tp_real_inference_tensor_clone_survives_collective_mutation(self):
        for tokens in (49, 33):
            observer, owner, quant, x = self.projection(tokens)

            def apply(layer, x, bias=None):
                return self.torch.nn.functional.linear(x, layer.weight, bias)

            result = observer.observe_out_proj_apply(owner, quant, apply, owner, x)
            expected = result[:33].clone()
            result.add_(10)
            capture = observer.out_proj_pre_tp
            self.assertFalse(capture["input_version_available"])
            self.assertEqual(capture["output_parallel"]["selected_shape"], (33, 6))
            self.assertTrue(self.torch.equal(capture["output_parallel"]["values"], expected))
            self.assertEqual(observer.copies.bytes, 33 * 6 * 2)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                observer.observe_out_proj_apply(owner, quant, apply, owner, x)

    def test_pre_tp_cap_and_weight_mutation_reject_without_copy(self):
        observer, owner, quant, x = self.projection(limit=33 * 6 * 2 - 1)

        def apply(layer, x, bias=None):
            return self.torch.nn.functional.linear(x, layer.weight, bias)

        with self.assertRaisesRegex(ValueError, "before clone"):
            observer.observe_out_proj_apply(owner, quant, apply, owner, x)
        self.assertEqual(observer.copies.bytes, 0)
        self.assertIsNone(observer.out_proj_pre_tp)
        observer.copies = OBS.TokenCopies(49, 4096)

        def mutate(layer, x, bias=None):
            layer.weight.add_(1)
            return apply(layer, x, bias)

        with self.assertRaisesRegex(ValueError, "weight changed"):
            observer.observe_out_proj_apply(owner, quant, mutate, owner, x)
        self.assertEqual(observer.copies.bytes, 0)

    def test_noncontiguous_mrope_keeps_three_channels_and_common_columns(self):
        results = []
        for tokens in (49, 33):
            rope = self.rope()
            value = rope.positions[:, :tokens]
            copies = OBS.TokenCopies(tokens, 3 * 33 * value.element_size())
            result = copies.record_mrope_positions(value, rope, path="layer0_entry.positions")
            self.assertEqual(result["source_stride"], (65, 1))
            self.assertEqual(result["selected_shape"], (3, 33))
            self.assertEqual(result["query_axis"], 1)
            expected = value[:, :33].clone()
            value.fill_(-1)
            self.assertTrue(self.torch.equal(result["values"], expected))
            with self.assertRaisesRegex(ValueError, "before clone"):
                copies.record_mrope_positions(value, rope, path="layer0_entry.positions")
            results.append(result)
        self.assertTrue(READER.compare_values(*results)["all_equal"])
        results[1]["query_axis"] = 0
        self.assertFalse(READER.compare_values(*results)["all_equal"])

    def test_same_shape_stride_copy_offset_view_and_wrong_dims_are_rejected(self):
        rope = self.rope()
        value = rope.positions[:, :49]
        separate = self.torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="cpu")
        separate.copy_(value)
        invalid = [separate, rope.positions[:, 1:50], value[:, :48], value.view(self.torch.float64), value.T]
        for candidate in invalid:
            copies = OBS.TokenCopies(49, 4096)
            with self.assertRaisesRegex(ValueError, r"layer0_entry.positions: shape=.*queries=49.*prefix alias"):
                copies.record_mrope_positions(candidate, rope, path="layer0_entry.positions")
            self.assertEqual(copies.bytes, 0)
        rope.num_dims = 4
        with self.assertRaisesRegex(ValueError, "3-channel"):
            OBS.TokenCopies(49, 4096).record_mrope_positions(value, rope, path="layer0_entry.positions")

    def test_only_entry_positions_use_axis_one_and_current_owner_must_match(self):
        trace = Trace()
        rope = self.rope()
        trace.runner.model_state = SimpleNamespace(rope_state=rope)
        observer = OBS.Layer0Observation(trace, byte_limit=4096)
        observer.install()
        observer.copies = OBS.TokenCopies(49, 4096)
        operands = {
            "hidden_states": self.torch.zeros(49, 4, device="cpu"),
            "residual": None,
            "positions": rope.positions[:, :49],
        }
        entry = observer.record_entry(operands)
        self.assertEqual(entry["hidden_states"]["query_axis"], 0)
        self.assertEqual(entry["positions"]["query_axis"], 1)
        trace.runner.model_state.rope_state = SimpleNamespace(num_dims=3, positions=rope.positions)
        with self.assertRaisesRegex(ValueError, "current rope_state owner changed"):
            observer.record_entry(operands)
        with self.assertRaisesRegex(ValueError, r"layer0_entry.hidden_states: shape=\(3, 49\).*queries=49"):
            OBS.TokenCopies(49, 4096).record({"hidden_states": rope.positions[:, :49]}, path="layer0_entry")


if __name__ == "__main__":
    unittest.main()
