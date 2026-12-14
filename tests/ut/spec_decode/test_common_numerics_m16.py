# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute production routing and binding guards without importing the SDK."""

import ast
import contextlib
import copy
import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
V4 = "qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4"
V5 = "qwen3_5_fixed64_ba16_norm16_qs1_ref_v5"
V6 = "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6"
V7 = "qwen3_5_fixed16_norm16_q1b16kv128_v7"


def nodes(path):
    return ast.parse((ROOT / path).read_text())


def execute(body, namespace=None):
    namespace = {} if namespace is None else namespace
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *body], type_ignores=[]))
    exec(compile(module, "production-ast", "exec"), namespace)
    return namespace


def function(path, name, namespace=None):
    node = next(n for n in ast.walk(nodes(path)) if isinstance(n, ast.FunctionDef) and n.name == name)
    return execute([node], namespace)[name]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Norm:
    def __init__(self):
        self.weight = NS(shape=(5120,))


class Attention:
    sinks = sliding_window = kv_sharing_target_layer_name = None


def model_fixture(mode, bad=None):
    norms = {
        f"layers.{i}.{suffix}": Norm() for i in range(64) for suffix in ("input_layernorm", "post_attention_layernorm")
    }
    norms["norm"] = Norm()
    attention = {f"layers.{i}.self_attn.attn": NS(impl=Attention()) for i in range(3, 64, 4)}
    if bad == "width":
        norms["norm"].weight.shape = (4096,)
    if bad == "duplicate":
        norms["norm"] = norms["layers.0.input_layernorm"]
    if bad == "attention":
        next(iter(attention.values())).impl.sliding_window = 16
    language = NS(model=NS(get_submodule=lambda name: (norms | attention)[name]))
    calls = []

    class Base:
        def __init__(self, **kwargs):
            self.language_model = language

    modules = {}
    for name, values in {
        "vllm_ascend.ascend_config": {
            "get_ascend_config": lambda: NS(target_numerics=mode, target_linear_execution="fixed_row_tile")
        },
        "vllm_ascend.ops.layernorm": {"AscendGemmaRMSNorm": Norm},
        "vllm_ascend.attention.attention_v1": {"AscendAttentionBackendImpl": Attention},
        "vllm_ascend.ops.stable_linear": {
            "enable_target_reference_matrix_methods": lambda model, **kw: calls.append((model, kw))
        },
    }.items():
        module = ModuleType(name)
        module.__dict__.update(values)
        modules[name] = module
    original = next(
        n
        for n in nodes("vllm_ascend/models/qwen3_5_vl.py").body
        if isinstance(n, ast.ClassDef) and n.name == "_AscendVLPreprocessMixin"
    )
    method = copy.deepcopy(next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"))
    stop = next(
        i
        for i, n in enumerate(method.body)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "input_norm" for t in n.targets)
    )
    method.body = method.body[:stop]
    cls = ast.ClassDef(
        name="Mixin", bases=[ast.Name(id="Base", ctx=ast.Load())], keywords=[], body=[method], decorator_list=[]
    )
    constructor = execute([cls], {"Base": Base})["Mixin"]
    return constructor, modules, calls, norms, attention, language


class M16RoutingTests(unittest.TestCase):
    def test_actual_model_route_preserves_old_versions_and_marks_only_target(self):
        for mode, tile in (("native", None), (V4, 16), (V5, 64), (V6, 64), (V7, 16)):
            with self.subTest(mode=mode):
                constructor, modules, calls, norms, attention, language = model_fixture(mode)
                with patch.dict(sys.modules, modules):
                    constructor(vllm_config=object())
                self.assertEqual(len(calls), int(tile is not None))
                if tile is not None:
                    self.assertIs(calls[0][0], language)
                    self.assertEqual(
                        calls[0][1], dict(decoder_row_tile=tile, head_row_tile=tile, linear_execution="fixed_row_tile")
                    )
                self.assertEqual(
                    sum(getattr(n, "_target_numerics", None) == mode for n in norms.values()), 129 if tile else 0
                )
                self.assertEqual(
                    sum(getattr(n.impl, "_target_numerics", None) == mode for n in attention.values()),
                    16 if tile else 0,
                )

    def test_actual_model_geometry_and_attention_guards_reject(self):
        for bad in ("width", "duplicate", "attention"):
            constructor, modules, *_ = model_fixture(V7, bad)
            with self.subTest(bad=bad), patch.dict(sys.modules, modules), self.assertRaises(ValueError):
                constructor(vllm_config=object())

    def test_actual_norm_keeps_residual_none_native(self):
        sdk = ModuleType("torch_npu")
        sdk.npu_add_rms_norm = lambda *args: ("sdk", None, "residual")
        stable = ModuleType("vllm_ascend.ops.stable_norm_ref")
        stable.fixed_row_tile_add_rms_norm = lambda *args: ("fixed16", "residual")
        cls = next(
            n
            for n in nodes("vllm_ascend/ops/layernorm.py").body
            if isinstance(n, ast.ClassDef) and n.name == "AscendGemmaRMSNorm"
        )
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward_oot")
        norm = execute([method], {"DeviceOperator": NS(npu_gemma_rms_norm=lambda *args: "native-single")})[method.name]
        with patch.dict(sys.modules, {sdk.__name__: sdk, stable.__name__: stable}):
            for mode in (V6, V7):
                owner = NS(_target_numerics=mode, weight=0.0, variance_epsilon=1e-6)
                self.assertEqual(norm(owner, "x", "r"), ("fixed16", "residual"))
                self.assertEqual(norm(owner, "x"), "native-single")
            self.assertEqual(norm(NS(weight=0.0, variance_epsilon=1e-6), "x", "r"), ("sdk", "residual"))

    def test_actual_attention_v7_uses_unchanged_v6_b16(self):
        modules = {}
        for suffix, result in (("stable_attention_q1b16", "b16"), ("stable_attention_ref", "qs1")):
            module = ModuleType("vllm_ascend.ops." + suffix)
            module.canonical_valid_prefix_attention = lambda *args, result=result: result
            modules[module.__name__] = module
        forward = function(
            "vllm_ascend/attention/attention_v1.py",
            "forward_impl",
            {"attention_transfer_window": contextlib.nullcontext},
        )
        with patch.dict(sys.modules, modules):
            for mode, expected in ((V4, "qs1"), (V5, "qs1"), (V6, "b16"), (V7, "b16")):
                self.assertEqual(forward(NS(_target_numerics=mode), None, None, None, None, None, None), expected)

    def test_actual_memory_reserve_is_paid_before_planning(self):
        config = NS(target_numerics="native", sparse_kv_offload_config=NS(enabled=False))
        reserve = function(
            "vllm_ascend/worker/worker.py",
            "_apply_kv_offload_decode_memory_constraints",
            dict(get_ascend_config=lambda: config, GiB_bytes=1024**3, logger=NS(info=lambda *a: None)),
        )
        owner = NS()
        self.assertEqual(reserve(owner, 1024**3), 1024**3)
        self.assertEqual(owner.common_attention_workspace_reserve_bytes, 0)
        for mode in (V6, V7):
            config.target_numerics = mode
            self.assertEqual(reserve(owner, 1024**3), 896 * 1024**2)
            self.assertEqual(owner.common_attention_workspace_reserve_bytes, 128 * 1024**2)
            with self.assertRaises(ValueError):
                reserve(owner, 128 * 1024**2)

    def test_actual_four_role_entry_and_target_only_guard(self):
        def require(value, message):
            if not value:
                raise ValueError(message)

        options = function(
            "benchmarks/amtb/run_continuous.py", "decoding_options", {"Path": Path, "common": NS(require=require)}
        )
        for role in ("AR", "native", "fixed", "ON"):
            args = NS(
                target_numerics=V7,
                target_only=role == "AR",
                amtb="ON" if role == "ON" else "OFF",
                fixed_budget=15 if role == "fixed" else None,
                calibration_profile="fresh-v7" if role == "ON" else None,
                hard_budget_cap=None,
                tree_backend="megatree",
                draft="draft",
            )
            result = options(args, {"role": role})
            self.assertEqual(result["additional_config"]["target_numerics"], V7)
            self.assertEqual(result["speculative_config"] is None, role == "AR")
            if role == "AR":
                args.amtb = "ON"
                with self.assertRaises(ValueError):
                    options(args, {})


class M16QualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repro = load("benchmarks/amtb/reproduce_gsm_numerics.py", "_common_m16_reproduction_cpu")

    def binding(self, role="TREE15"):
        return [
            dict(
                rank=rank,
                numerical_version=V7,
                status_installs_numerics=False,
                common_attention_workspace_reserve_bytes=128 * 1024**2,
                matrix_count=305,
                matrix_keep_nd_count=305,
                linear_execution="fixed_row_tile",
                decoder_execution_counts={"fixed_row_tile": 304},
                head_execution_counts={"fixed_row_tile": 1},
                decoder_row_tile_counts={"16": 304},
                head_row_tile_counts={"16": 1},
                matrix_method_counts={"FixedRowTargetLinearMethod": 304, "FixedRowTargetHeadMethod": 1},
                matrix_format_counts={"ND": 305},
                matrix_dtype_counts={"torch.bfloat16": 305},
                norm_site_count=129,
                marked_norm_site_count=129,
                norm_contract="residual=None stays native",
                full_attention_count=16,
                marked_full_attention_count=16,
                actual_head_method="FixedRowTargetHeadMethod",
                speculator_is_none=role == "AR",
                actual_shared_head_alias=role != "AR",
                draft_fixed_nonhead=[],
                request_slots_before_generation=0,
                actual_budget=None if role == "AR" else int(role[4:]),
                physical_capacity=None if role == "AR" else int(role[4:]),
            )
            for rank in (0, 1)
        ]

    def test_actual_binding_accepts_v7_all_capacities_and_ar(self):
        for role in ("AR", "TREE7", "TREE15", "TREE24", "TREE32", "TREE48"):
            self.repro.check_binding(self.binding(role), role, V7)

    def test_actual_binding_rejects_old_routes_unpaid_memory_and_live_slots(self):
        for change in (
            dict(numerical_version=V6),
            dict(decoder_row_tile_counts={"64": 256, "16": 48}),
            dict(head_row_tile_counts={"64": 1}),
            dict(common_attention_workspace_reserve_bytes=0),
            dict(draft_fixed_nonhead=["draft.decoder"]),
            dict(request_slots_before_generation=1),
            dict(status_installs_numerics=True),
            dict(physical_capacity=48),
            dict(rank=0),
            dict(marked_full_attention_count=0),
            dict(actual_shared_head_alias=False),
        ):
            rows = self.binding()
            rows[1].update(change)
            with self.subTest(change=change), self.assertRaises(AssertionError):
                self.repro.check_binding(rows, "TREE15", V7)

    def test_actual_reproduction_configuration_forwards_mode_and_own_capacity(self):
        args = NS(
            model="target",
            draft="draft",
            target_numerics=V7,
            pool=None,
            selector="native",
            max_tokens=1536,
        )
        for role in ("AR", "TREE7", "TREE15", "TREE24", "TREE32", "TREE48"):
            result = self.repro.configuration(args, role, Path("/local/output"))
            self.assertEqual(result["additional_config"]["target_numerics"], V7)
            self.assertNotIn("num_gpu_blocks_override", result)
            self.assertEqual("speculative_config" in result, role != "AR")
            if role != "AR":
                self.assertEqual(result["additional_config"]["tree_spec_config"]["budget"], int(role[4:]))

    def test_actual_profile_rejects_old_numeric_identity(self):
        calibration = load(
            "vllm_ascend/worker/v2/spec_decode/tree/calibration_profile.py", "_common_m16_calibration_cpu"
        )
        fixture = load("tests/ut/spec_decode/test_tree_budget_calibration.py", "_common_m16_profile_fixture_cpu")
        identity = fixture.identity()
        identity["runtime_versions"]["target_numerics"] = V7
        bands, rows = fixture.fixtures()
        profile, _ = calibration.calibrate_profile(
            identity, calibration.megatree_capabilities(48), bands, rows, fallback_budget=15
        )
        calibration.BudgetProfile.from_dict(profile.to_dict(), identity, profile.capabilities)
        old = copy.deepcopy(identity)
        old["runtime_versions"]["target_numerics"] = V6
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            calibration.BudgetProfile.from_dict(profile.to_dict(), old, profile.capabilities)

    def test_backend_identity_includes_modified_production_routing_files(self):
        namespace = {"Path": Path, "hashlib": hashlib}
        discover = function(
            "vllm_ascend/worker/v2/spec_decode/tree/runtime_profile.py", "backend_source_files", namespace
        )
        files = discover(ROOT / "vllm_ascend/worker/v2/spec_decode/tree")
        for path in (
            "worker/worker.py",
            "ascend_config.py",
            "models/qwen3_5_vl.py",
            "ops/layernorm.py",
            "attention/attention_v1.py",
        ):
            self.assertIn(ROOT / "vllm_ascend" / path, files)


class BMM16ExecutionTests(M16QualificationTests):
    def test_actual_bmm_route_bounds_shape_and_bias(self):
        tree = nodes("vllm_ascend/ops/stable_linear.py")
        constants = [n for n in tree.body if isinstance(n, ast.Assign)]
        ns = execute(constants)
        route = function("vllm_ascend/ops/stable_linear.py", "use_bmm16", ns)
        for rows in range(0, 162):
            for shape in ((48, 5120), (5120, 3072), (7168, 5120), (151936, 5120)):
                for bias in (False, True):
                    self.assertEqual(
                        route(rows, shape, bias), not bias and shape in ((48, 5120), (5120, 3072)) and 32 <= rows <= 128
                    )

    def test_actual_installer_routes_exact112_and_keeps_head_fixed(self):
        class Linear:
            pass

        class Embedding:
            pass

        modules = {}
        for name, values in {
            "vllm.model_executor.layers.vocab_parallel_embedding": {"UnquantizedEmbeddingMethod": Embedding},
            "vllm_ascend.ops.linear": {"AscendUnquantizedLinearMethod": Linear},
        }.items():
            module = ModuleType(name)
            module.__dict__.update(values)
            modules[name] = module
        tree = nodes("vllm_ascend/ops/stable_linear.py")
        ns = execute([n for n in tree.body if isinstance(n, ast.Assign)])
        ns.update(torch=NS(bfloat16="bf16"), _fixed_target_matrix_apply=lambda *a: None)
        install = function("vllm_ascend/ops/stable_linear.py", "enable_target_reference_matrix_methods", ns)

        def fixture(count=112):
            entries = []
            for i in range(304):
                shape = ((48, 5120) if i < 48 else (5120, 3072)) if i < count else (7168, 5120)
                entries.append(
                    (
                        f"model.layers.{i}.matrix",
                        NS(quant_method=Linear(), weight=NS(ndim=2, dtype="bf16", shape=shape)),
                    )
                )
            entries.append(
                ("lm_head", NS(quant_method=Embedding(), weight=NS(ndim=2, dtype="bf16", shape=(151936, 5120))))
            )
            return NS(named_modules=lambda: iter(entries), logits_processor=NS(head_dtype=None)), entries

        with patch.dict(sys.modules, modules):
            for mode, expected in (("fixed_row_tile", 0), ("bmm16_two_families_v1", 112)):
                model, entries = fixture()
                install(model, linear_execution=mode)
                self.assertEqual(
                    sum(m.quant_method._target_linear_execution == "bmm16_two_families_v1" for _, m in entries),
                    expected,
                )
                self.assertEqual(entries[-1][1].quant_method._target_linear_execution, "fixed_row_tile")
                self.assertTrue(all(m.quant_method._target_row_tile == 16 for _, m in entries))
            for kwargs in (
                dict(linear_execution="unknown"),
                dict(linear_execution="bmm16_two_families_v1", decoder_row_tile=64),
                dict(linear_execution="bmm16_two_families_v1", head_row_tile=64),
            ):
                with self.assertRaises(ValueError):
                    install(fixture()[0], **kwargs)
            with self.assertRaisesRegex(ValueError, "112"):
                install(fixture(111)[0], linear_execution="bmm16_two_families_v1")

    def test_actual_binding_requires_bmm112_fixed192_head_fixed(self):
        for role in ("AR", "TREE15"):
            rows = self.binding(role)
            for row in rows:
                row.update(
                    linear_execution="bmm16_two_families_v1",
                    decoder_execution_counts={"bmm16_two_families_v1": 112, "fixed_row_tile": 192},
                )
            self.repro.check_binding(rows, role, V7, "bmm16_two_families_v1")
            for change in (
                dict(decoder_execution_counts={"bmm16_two_families_v1": 111, "fixed_row_tile": 193}),
                dict(head_execution_counts={"bmm16_two_families_v1": 1}),
                dict(linear_execution="fixed_row_tile"),
            ):
                bad = copy.deepcopy(rows)
                bad[1].update(change)
                with self.assertRaises(AssertionError):
                    self.repro.check_binding(bad, role, V7, "bmm16_two_families_v1")


if __name__ == "__main__":
    unittest.main()
