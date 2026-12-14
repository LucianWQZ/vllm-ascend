# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host contract tests; synthetic times below are not hardware evidence."""

import copy
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "_tree_budget_calibration_cpu", _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/calibration_profile.py"
)
_CALIBRATION = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _CALIBRATION
_SPEC.loader.exec_module(_CALIBRATION)
C = _CALIBRATION


def identity():
    return {
        "target": "unit-test-target-revision",
        "draft": "unit-test-draft-revision",
        "backend_revision": "unit-test-implementation",
        "device_type": "unit-test-device",
        "topology": "unit-test-tp-pair",
        "tp": 2,
        "dtype": "bfloat16",
        "attention_backend": "unit-test-attention",
        "execution_mode": "eager",
        "runtime_versions": {"torch": "unit-test-version"},
        "resource_limits": {
            "max_model_len": 2048,
            "max_num_seqs": 8,
            "max_tree_budget": 48,
            "live_reclaim_enabled": False,
        },
        "workload": "unit-test-csv-family",
    }


def fixtures():
    bands = [C.LoadBand("low", 1, 4, 2048), C.LoadBand("high", 5, 8, 2048)]
    rows = [
        C.BudgetMeasurement(band, n, f"{band}-frozen-input-1", wall, 100, r, r, True, r, n, 48)
        for band, r, n, wall in (
            ("low", 4, 15, 1.0),
            ("low", 4, 32, 0.7),
            ("high", 8, 15, 0.5),
            ("high", 8, 32, 0.8),
        )
    ]
    return bands, rows


class TestTreeBudgetCalibration(unittest.TestCase):
    def test_true_native_layout_is_validated_without_adaptive_capabilities(self):
        backend = C.tree_backend("megatree")
        for capacity in (15, 24, 32, 48):
            row = dict(
                backend="megatree",
                loaded_builder_class="DFlash2MegaTreeBuilder",
                loaded_builder_source=str(_ROOT / "vllm_ascend/worker/v2/spec_decode/tree/mega_tree_builder.py"),
                backend_capabilities=None,
                amtb="OFF",
                profile=None,
                builder_common_top64=False,
                physical_capacity=capacity,
                native_state_slots=capacity + 1,
                H=15,
                pool=64,
                child_topk=min(64, max(32, 1 << (capacity - 1).bit_length())),
            )
            backend.validate_worker(row)
            for wrong in (
                {"amtb": "ON"},
                {"profile": "continuous_v2"},
                {"builder_common_top64": True},
                {"native_state_slots": capacity},
                {"H": 14},
                {"pool": 32},
                {"child_topk": 16},
                {"loaded_builder_class": "DifferentBuilder"},
            ):
                with self.subTest(capacity=capacity, wrong=wrong), self.assertRaises(ValueError):
                    backend.validate_worker(dict(row, **wrong))

    def test_reclaim_enable_identity_rejects_cross_flag_profile_reuse(self):
        configured = identity()
        configured["resource_limits"]["live_reclaim_enabled"] = True
        bands, rows = fixtures()
        profile, _ = C.calibrate_profile(configured, C.megatree_capabilities(48), bands, rows, fallback_budget=15)
        C.BudgetProfile.from_dict(profile.to_dict(), configured, profile.capabilities)
        unsupported = profile.to_dict()
        unsupported["fallback_budget"] = 32
        with self.assertRaisesRegex(ValueError, "measured N15"):
            C.BudgetProfile.from_dict(unsupported, configured, profile.capabilities)
        disabled = copy.deepcopy(configured)
        disabled["resource_limits"]["live_reclaim_enabled"] = False
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            C.BudgetProfile.from_dict(profile.to_dict(), disabled, profile.capabilities)
        for wrong in (1, "true", None):
            disabled["resource_limits"]["live_reclaim_enabled"] = wrong
            with self.assertRaisesRegex(ValueError, "must be a bool"):
                C._identity_json(disabled)

    def profile(self, **kwargs):
        bands, rows = fixtures()
        return C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, rows, fallback_budget=15, **kwargs)

    def test_backend_stops_at_n_and_preserves_capacity_specific_plans(self):
        caps = C.megatree_capabilities(48)
        self.assertEqual(caps.budgets, (15, 24, 32, 48))
        plan = caps.plan(15)
        self.assertEqual(
            (plan.build_budget, plan.verify_budget, plan.storage_capacity, plan.state_slots), (15, 15, 48, 49)
        )
        self.assertEqual(C.megatree_capabilities(24).budgets, (24,))
        self.assertEqual(C.megatree_capabilities(32).budgets, (15, 32))
        with self.assertRaises(ValueError):
            C.megatree_capabilities(32).plan(24)
        self.assertEqual(caps.plan(24).build_budget, 24)
        for invalid in (16, 0, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                caps.plan(invalid)
        with self.assertRaises(ValueError):
            C.megatree_capabilities(64)
        bands, rows = fixtures()
        rows = [replace(row, budget=24, actual_budget=24) if row.budget == 32 else row for row in rows]
        capped = identity()
        capped["resource_limits"]["max_tree_budget"] = 24
        profile, _ = C.calibrate_profile(capped, caps, bands, rows, fallback_budget=15)
        self.assertEqual(profile.choose(4, False, 512, (15, 24, 32, 48)), 24)
        self.assertEqual(profile.choose(4, True, 512, (15, 24)), 15)

    def test_online_lookup_resource_filter_and_no_json_or_device_reads(self):
        profile, _ = self.profile()
        # Startup parsed the profile. The per-proposal lookup does no parsing.
        with patch.object(C.json, "loads", side_effect=AssertionError("hot-path parsing")):
            self.assertEqual(profile.choose(4, False, 512, (15, 32)), 32)
            self.assertEqual(profile.choose(5, False, 512, (15, 32)), 15)
            self.assertEqual(profile.choose(4, True, 512, (15, 32)), 15)
            self.assertEqual(profile.choose(None, None, None, (15, 32)), 15)
            self.assertEqual(profile.choose(0, False, 512, (15, 32)), 15)
            self.assertEqual(profile.choose(4, False, 512, (15, 32), waiting_prefills=1), 15)
            self.assertEqual(profile.choose(4, False, 512, (15,)), 15)
            self.assertIsNone(profile.choose(4, False, 512, ()))
            self.assertIsNone(profile.choose(4, False, 512))
            self.assertIsNone(profile.choose(8, False, 512, (32,)))
        for args in ((True, False, 512), (9, False, 512), (1, 0, 512), (1, False, 2049)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                profile.choose(*args)
        self.assertIsNone(profile.choose(4, False, 512, (24,)))  # Legal but unmeasured, so never selected.

    def test_selection_preserves_preference_and_budget_only_api(self):
        profile, _ = self.profile()
        for args, expected in (
            ((4, False, 512, (15,)), (15, 32)),
            ((4, False, 512, (15, 32)), (32, 32)),
            ((4, False, 512, ()), (None, 32)),
            ((5, False, 512, (15, 32)), (15, 15)),
            ((4, True, 512, (15, 32)), (15, 15)),
        ):
            with self.subTest(args=args):
                self.assertEqual(profile._choose_with_preference(*args), expected)
                self.assertEqual(profile.choose(*args), expected[0])

    def test_profile_reuse_and_stable_identity_invalidation(self):
        profile, _ = self.profile()
        content = profile.to_dict()
        configured = C.BudgetProfile.from_dict(content, identity(), profile.capabilities)
        content["rules"][0]["budget"] = 15
        self.assertEqual(configured.choose(4, False, 512, (15, 32)), 32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(profile.to_dict()))
            reused = C.BudgetProfile.load(path, identity(), profile.capabilities)
            self.assertEqual(reused.choose(4, False, 512, (15, 32)), 32)
            for key, value in (("target", "other-model"), ("topology", "other-pair"), ("tp", 4)):
                other = identity()
                other[key] = value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity mismatch"):
                    C.BudgetProfile.load(path, other, profile.capabilities)
            other = identity()
            other["resource_limits"]["max_num_seqs"] = 4
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                C.BudgetProfile.load(path, other, profile.capabilities)
            with self.assertRaisesRegex(ValueError, "capability mismatch"):
                C.BudgetProfile.load(path, identity(), C.megatree_capabilities(32))
            tampered = profile.to_dict()
            tampered["rules"][0]["budget"] = 24
            path.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                C.BudgetProfile.load(path, identity(), profile.capabilities)

    def test_failed_or_different_work_is_retained_but_never_selected(self):
        bands, rows = fixtures()
        failed = replace(rows[1], wall_seconds=0.01, output_tokens=0, completed_requests=0, correctness_passed=False)
        rows[1] = failed
        rows[3] = replace(rows[3], sample_id="different-input")
        profile, report = C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, rows, fallback_budget=15)
        self.assertEqual([rule.budget for rule in profile.rules], [15, 15])
        self.assertFalse(report["bands"]["low"]["candidates"]["32"]["correctness_passed"])
        self.assertFalse(report["bands"]["high"]["candidates"]["32"]["same_work"])
        self.assertEqual(report["sample_count"], 4)
        rows[0] = replace(rows[0], correctness_passed=False)
        with self.assertRaisesRegex(ValueError, "Safe fallback failed"):
            C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, rows, fallback_budget=15)

    def test_actual_capacity_and_consumption_are_not_configuration_labels(self):
        bands, rows = fixtures()
        rows[1] = replace(rows[1], actual_budget=15)
        profile, report = C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, rows, fallback_budget=15)
        self.assertEqual(profile.choose(4, False, 512, (15, 32)), 15)
        self.assertFalse(report["bands"]["low"]["candidates"]["32"]["actual_budget_matches"])
        rows[1] = replace(rows[1], storage_capacity=32)
        with self.assertRaisesRegex(ValueError, "physical capacities"):
            C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, rows, fallback_budget=15)

    def test_cost_only_tie_tolerance_and_calibration_bounds(self):
        bands, rows = fixtures()
        costs = [replace(row, full_production_cost=False) for row in rows]
        profile, report = C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, costs, fallback_budget=15)
        self.assertEqual(profile.selection_basis, "cost-only-conservative")
        self.assertEqual(profile.measured_budgets, (15,))
        self.assertEqual(profile.choose(4, False, 512, (15, 32)), 15)
        self.assertTrue(report["independent_service_confirmation_required"])
        rows[1] = replace(rows[1], wall_seconds=0.995)
        tied, _ = C.calibrate_profile(identity(), C.megatree_capabilities(48), bands, rows, fallback_budget=15)
        self.assertEqual(tied.choose(4, False, 512, (15, 32)), 15)
        with self.assertRaisesRegex(ValueError, "bounded"):
            self.profile(max_samples=3)
        capped = identity()
        capped["resource_limits"]["max_tree_budget"] = 15
        with self.assertRaisesRegex(ValueError, "hard budget limit"):
            C.calibrate_profile(capped, C.megatree_capabilities(48), bands, rows, fallback_budget=15)
        overlap = copy.copy(bands)
        overlap[1] = replace(bands[1], min_rows=4)
        with self.assertRaisesRegex(ValueError, "overlap"):
            C.calibrate_profile(identity(), C.megatree_capabilities(48), overlap, rows, fallback_budget=15)


class TestDeploymentIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        filename = _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/runtime_profile.py"
        spec = importlib.util.spec_from_file_location("_tree_deployment_identity_cpu", filename)
        cls.runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runtime)

    def test_runtime_environment_changes_invalidate_profile_without_hot_reads(self):
        with patch.dict(os.environ, {}, clear=True):
            baseline = self.runtime._execution_environment()
        self.assertTrue(all(value == "default" for value in baseline.values()))
        with patch.dict(os.environ, {"UNRELATED_CPU_TEST_SETTING": "changed"}, clear=True):
            self.assertEqual(self.runtime._execution_environment(), baseline)
        configured = identity()
        configured["runtime_versions"].update(baseline)
        bands, rows = fixtures()
        profile, _ = C.calibrate_profile(configured, C.megatree_capabilities(48), bands, rows, fallback_budget=15)
        C.BudgetProfile.from_dict(profile.to_dict(), configured, profile.capabilities)
        for name, value in (
            ("HCCL_OP_EXPANSION_MODE", "AICPU_CacheDisable"),
            ("HCCL_DETERMINISTIC", "true"),
            ("LCCL_DETERMINISTIC", "1"),
            ("HCCL_BUFFSIZE", "1024"),
            ("HCCL_ALGO", "allreduce=level0:NA;level1:ring"),
            ("OMP_NUM_THREADS", "4"),
            ("FLA_USE_FAST_OPS", "1"),
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: value}, clear=True):
                actual = copy.deepcopy(configured)
                actual["runtime_versions"].update(self.runtime._execution_environment())
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    C.BudgetProfile.from_dict(profile.to_dict(), actual, profile.capabilities)
                measured, _ = C.calibrate_profile(actual, C.megatree_capabilities(48), bands, rows, fallback_budget=15)
                C.BudgetProfile.from_dict(measured.to_dict(), actual, measured.capabilities)
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    C.BudgetProfile.from_dict(measured.to_dict(), configured, measured.capabilities)
        for explicit in ("", "default"):
            with patch.dict(os.environ, {"HCCL_OP_EXPANSION_MODE": explicit}, clear=True):
                self.assertNotEqual(self.runtime._execution_environment(), baseline)
        with patch.object(self.runtime, "_execution_environment", side_effect=AssertionError("Hot env read")):
            self.assertEqual(profile.choose(4, False, 512, (15, 32)), 32)

    def test_actual_deployment_discovery_includes_environment_snapshot(self):
        tree_config = SimpleNamespace(
            amtb_max_budget=None, budget=48, amtb_live_reclaim=False, amtb_profile="continuous_v2"
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(dtype="bfloat16", max_model_len=2048),
            speculative_config=SimpleNamespace(draft_model_config=object()),
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            scheduler_config=SimpleNamespace(max_num_seqs=8),
        )
        modules = {
            "torch": SimpleNamespace(__version__="cpu", npu=SimpleNamespace(get_device_name=lambda _: "cpu")),
            "torch_npu": SimpleNamespace(__version__="cpu"),
            "triton": SimpleNamespace(__version__="cpu"),
            "vllm": SimpleNamespace(__version__="cpu", __file__=str(_ROOT / "vllm/__init__.py")),
            "vllm_ascend.ascend_config": SimpleNamespace(
                get_tree_spec_config=lambda _: tree_config,
                get_ascend_config=lambda: SimpleNamespace(target_numerics="native"),
            ),
        }
        topology = "Phy-ID0 Phy-ID1\nPhy-ID0 X SIO\nPhy-ID1 SIO X\n"
        with (
            patch.dict(sys.modules, modules),
            patch.dict(
                os.environ,
                {"ASCEND_RT_VISIBLE_DEVICES": "0,1", "HCCL_OP_EXPANSION_MODE": "AICPU_CacheDisable"},
                clear=True,
            ),
            patch.object(self.runtime, "_model_identity", return_value="cpu-model"),
            patch.object(self.runtime, "_cann_version", return_value="cpu-cann"),
            patch.object(self.runtime, "source_digest", return_value="cpu-digest") as digest,
            patch.object(self.runtime.subprocess, "run", return_value=SimpleNamespace(stdout=topology)),
            patch.object(self.runtime, "_execution_environment", wraps=self.runtime._execution_environment) as snapshot,
        ):
            actual = self.runtime.discover_deployment_identity(config, SimpleNamespace(num_blocks=2176), "cpu")
            snapshot.assert_called_once_with()
        self.assertEqual(actual["runtime_versions"]["env.HCCL_OP_EXPANSION_MODE"], "set:AICPU_CacheDisable")
        self.assertEqual(actual["runtime_versions"]["env.FLA_USE_FAST_OPS"], "default")
        self.assertEqual(actual["runtime_versions"]["target_numerics"], "native")
        self.assertEqual(actual["execution_mode"], "eager-synchronous-isolated-complete-prefill")
        self.assertTrue(any(path.name == "op.py" for path in digest.call_args_list[1].args[0]))
        C._identity_json(actual)

    def test_inventory_covers_production_tree_kernels_and_recurrent_state(self):
        tree = _ROOT / "vllm_ascend/worker/v2/spec_decode/tree"
        paths = self.runtime.backend_source_files(tree)
        kernels = _ROOT / "vllm_ascend/ops/triton/spec_decode/tree"
        self.assertEqual({path for path in paths if path.parent == kernels}, set(kernels.glob("*.py")))
        self.assertIn(_ROOT / "vllm_ascend/worker/v2/model_states/tree_mamba_hybrid.py", paths)
        self.assertIn(_ROOT / "vllm_ascend/worker/worker.py", paths)
        self.assertIn(_ROOT / "vllm_ascend/ascend_config.py", paths)
        self.assertEqual(len(paths), len(set(paths)))
        self.assertTrue(all(path.is_file() for path in paths))

    def test_single_kernel_or_state_change_rejects_an_existing_profile(self):
        tree = _ROOT / "vllm_ascend/worker/v2/spec_decode/tree"
        actual_root = tree.parents[3]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "vllm_ascend"
            for original in self.runtime.backend_source_files(tree):
                copied = root / original.relative_to(actual_root)
                copied.parent.mkdir(parents=True, exist_ok=True)
                copied.write_bytes(original.read_bytes())
            copied_tree = root / tree.relative_to(actual_root)
            paths = self.runtime.backend_source_files(copied_tree)
            baseline = self.runtime.source_digest(paths)
            configured = identity()
            configured["backend_revision"] = baseline
            bands, rows = fixtures()
            profile, _ = C.calibrate_profile(configured, C.megatree_capabilities(48), bands, rows, fallback_budget=15)
            C.BudgetProfile.from_dict(profile.to_dict(), configured, profile.capabilities)
            changed_files = [path for path in paths if path.parent.name == "tree" and "/ops/" in str(path)]
            changed_files.append(root / "worker/v2/model_states/tree_mamba_hybrid.py")
            changed_files.extend((root / "worker/worker.py", root / "ascend_config.py"))
            for changed in changed_files:
                with self.subTest(changed=changed.relative_to(root)):
                    content = changed.read_bytes()
                    changed.write_bytes(content + b"\n# CPU fixture: one production file changed.\n")
                    actual = copy.deepcopy(configured)
                    actual["backend_revision"] = self.runtime.source_digest(paths)
                    self.assertNotEqual(actual["backend_revision"], baseline)
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        C.BudgetProfile.from_dict(profile.to_dict(), actual, profile.capabilities)
                    changed.write_bytes(content)
            unrelated = root / "unrelated.py"
            unrelated.write_text("Not a production tree dependency.\n")
            self.assertEqual(self.runtime.source_digest(self.runtime.backend_source_files(copied_tree)), baseline)
            with patch.object(Path, "read_bytes", side_effect=AssertionError("Hot-path source scan")):
                self.assertEqual(profile.choose(4, False, 512, (15, 32)), 32)

    def test_configured_model_identity_binds_configuration_and_explicit_revision(self):
        contents = {"architecture": "unit-model", "width": 256}
        model = SimpleNamespace(
            model="unit-release-directory",
            revision=None,
            hf_config=SimpleNamespace(to_dict=lambda: contents),
            multimodal_config=None,
        )
        baseline = self.runtime._model_identity(model)
        self.assertEqual(baseline, self.runtime._model_identity(model))
        model.revision = "explicit-immutable-release"
        self.assertNotEqual(baseline, self.runtime._model_identity(model))
        model.revision = None
        contents["width"] = 512
        self.assertNotEqual(baseline, self.runtime._model_identity(model))

    def test_actual_multimodal_modes_invalidate_a_retained_profile(self):
        class MultimodalConfig:
            language_model_only = False
            enable_mm_embeds = False
            skip_mm_profiling = False

            def __init__(self):
                self.limits = {"image": 2, "video": 1, "unsupported": 17}

            def get_limit_per_prompt(self, modality):
                return 0 if self.language_model_only else self.limits[modality]

        def processing_info(model):
            # Match the native provider's effective limit, including its cap.
            return SimpleNamespace(
                allowed_mm_limits={
                    name: min(model.multimodal_config.get_limit_per_prompt(name), maximum)
                    for name, maximum in (("video", 4), ("image", 8))
                }
            )

        target = SimpleNamespace(
            model="unit-target",
            revision=None,
            hf_config=SimpleNamespace(to_dict=lambda: {"architecture": "unit-mm-model"}),
            multimodal_config=MultimodalConfig(),
        )
        draft = copy.deepcopy(target)
        draft.model = "unit-text-draft"
        draft.multimodal_config = None
        registry = SimpleNamespace(get_processing_info=processing_info)

        def deployment(target_model, draft_model):
            actual = identity()
            actual["target"] = self.runtime._model_identity(target_model)
            actual["draft"] = self.runtime._model_identity(draft_model)
            return actual

        with patch.dict(
            sys.modules,
            {"vllm.multimodal": SimpleNamespace(MULTIMODAL_REGISTRY=registry)},
        ):
            configured = deployment(target, draft)
            bands, rows = fixtures()
            profile, _ = C.calibrate_profile(configured, C.megatree_capabilities(48), bands, rows, fallback_budget=15)
            C.BudgetProfile.from_dict(
                profile.to_dict(),
                deployment(copy.deepcopy(target), draft),
                profile.capabilities,
            )
            for change in (
                "language_model_only",
                "image_limit",
                "video_limit",
                "enable_mm_embeds",
                "skip_mm_profiling",
                "absent",
                "draft",
            ):
                with self.subTest(change=change):
                    actual_target, actual_draft = (
                        copy.deepcopy(target),
                        copy.deepcopy(draft),
                    )
                    mm = actual_target.multimodal_config
                    if change in (
                        "language_model_only",
                        "enable_mm_embeds",
                        "skip_mm_profiling",
                    ):
                        setattr(mm, change, True)
                    elif change in ("image_limit", "video_limit"):
                        mm.limits[change.removesuffix("_limit")] = 0
                    elif change == "absent":
                        actual_target.multimodal_config = None
                    else:
                        actual_draft.multimodal_config = copy.deepcopy(mm)
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        C.BudgetProfile.from_dict(
                            profile.to_dict(),
                            deployment(actual_target, actual_draft),
                            profile.capabilities,
                        )
            equivalent = copy.deepcopy(target)
            equivalent.multimodal_config.limits["unsupported"] = 99
            self.assertEqual(configured, deployment(equivalent, draft))
            for limit in (8, 999):
                equivalent.multimodal_config.limits["image"] = limit
                if limit == 8:
                    capped = deployment(equivalent, draft)
                else:
                    self.assertEqual(capped, deployment(equivalent, draft))
            zero = copy.deepcopy(target)
            zero.multimodal_config.limits.update(image=0, video=0)
            zero_profile, _ = C.calibrate_profile(
                deployment(zero, draft), C.megatree_capabilities(48), bands, rows, fallback_budget=15
            )
            zero.multimodal_config.language_model_only = True
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                C.BudgetProfile.from_dict(zero_profile.to_dict(), deployment(zero, draft), zero_profile.capabilities)
            with patch.object(
                self.runtime,
                "_multimodal_identity",
                side_effect=AssertionError("Hot MM discovery"),
            ):
                self.assertEqual(profile.choose(4, False, 512, (15, 32)), 32)


class TestCalibrationCollector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        filename = _ROOT / "benchmarks/amtb/collect_budget_calibration.py"
        spec = importlib.util.spec_from_file_location("_tree_budget_collector_cpu", filename)
        cls.collector = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(filename.parent), *sys.path]):
            spec.loader.exec_module(cls.collector)

    @staticmethod
    def plan_fixture(root, **changes):
        (root / "requests.json").write_text(json.dumps([{"group": f"unit-{i}"} for i in range(8)]))
        plan = dict(
            model="unit-test-model",
            draft="unit-test-draft",
            context=2048,
            max_num_seqs=4,
            fallback_budget=15,
            loads=[
                {
                    "requests": "requests.json",
                    "concurrency": 4,
                    "band": {"name": "low", "min_rows": 1, "max_rows": 4, "max_context": 2048},
                }
            ],
        )
        plan.update(changes)
        args = SimpleNamespace(
            plan=root / "plan.json",
            output=root / "output",
            run=False,
            max_model_loads=5,
            max_seconds=5,
            max_services=10,
            relative_tolerance=0.02,
        )
        return plan, args

    def test_customer_cap_and_context_scope_preflight(self):
        capped = {"reference_budget": 24, "hard_budget_cap": 24, "budgets": [15, 24], "num_gpu_blocks": 1000}
        invalid = [
            ({"hard_budget_cap": 24, "budgets": [15, 24]}, "reference_budget"),
            ({**capped, "reference_budget": 32}, "hard_budget_cap"),
            ({**capped, "budgets": [15, 32]}, "hard_budget_cap"),
            ({**capped, "fallback_budget": 32}, "hard_budget_cap"),
            ({"reference_budget": 16}, "not supported"),
            ({"hard_budget_cap": True}, "not supported"),
            ({"hard_budget_cap": 16}, "not supported"),
            ({"fallback_budget": 15.0}, "not supported"),
            ({"num_gpu_blocks": True}, "num_gpu_blocks"),
            ({"num_gpu_blocks": 0}, "num_gpu_blocks"),
            ({"num_gpu_blocks": 1000.0}, "num_gpu_blocks"),
            ({"native_pool_safety_blocks": True}, "native_pool_safety_blocks"),
            ({"native_pool_safety_blocks": -1}, "native_pool_safety_blocks"),
            ({"native_pool_safety_blocks": 3}, "native_pool_safety_blocks"),
            ({"num_gpu_blocks": 1000, "native_pool_safety_blocks": 1}, "must be0"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for changes in ({}, capped, {**capped, "reference_budget": 15}, {"num_gpu_blocks": 1000}):
                plan, args = self.plan_fixture(root, **changes)
                args.plan.write_text(json.dumps(plan))
                result = self.collector.collect(args)
                self.assertEqual(result["reference_budget"], changes.get("reference_budget", 48))
                self.assertEqual(result["hard_budget_cap"], changes.get("hard_budget_cap", 48))
                self.assertEqual(result["num_gpu_blocks"], changes.get("num_gpu_blocks"))
                self.assertEqual(result["native_pool_safety_blocks"], 0 if "num_gpu_blocks" in changes else 2)
            for changes, error in invalid + [
                ({"min_context": 1}, "narrow context"),
                ({"max_context": 1024}, "narrow context"),
            ]:
                plan, args = self.plan_fixture(root)
                if set(changes) & {"min_context", "max_context"}:
                    plan["loads"][0]["band"].update(changes)
                else:
                    plan.update(changes)
                args.plan.write_text(json.dumps(plan))
                for run in (False, True):
                    args.run = run
                    with (
                        self.subTest(changes=changes, run=run),
                        patch.object(self.collector, "launch", side_effect=AssertionError("Unexpected model")),
                        self.assertRaisesRegex(ValueError, error),
                    ):
                        self.collector.collect(args)
                self.assertFalse(args.output.exists())

    def test_native_pool_requires_c48_reference_before_any_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for reference in (15, 24):
                plan, args = self.plan_fixture(root, reference_budget=reference, hard_budget_cap=24, budgets=[15, 24])
                args.plan.write_text(json.dumps(plan))
                for run in (False, True):
                    args.run = run
                    with (
                        self.subTest(reference=reference, run=run),
                        patch.object(self.collector, "launch", side_effect=AssertionError("Unexpected model")),
                        self.assertRaisesRegex(ValueError, "same native reference capacity"),
                    ):
                        self.collector.collect(args)
                self.assertFalse(args.output.exists())

    def test_stub_launch_keeps_native_reference_and_c48_customer_cap(self):
        # Stub service content isolates argv/identity checks; no model evidence.
        cases = [
            (48, 48, None, "CPU_STOP_AFTER_ON_ARGV"),
            (24, 24, None, "CPU_STOP_AFTER_ON_ARGV"),
            (15, 24, None, "CPU_STOP_AFTER_ON_ARGV"),
        ]
        cases += [
            (24, 24, damage, error)
            for damage, error in (
                ("OFF_capacity", "actual native OFF24"),
                ("OFF_context", "resource limits"),
                ("OFF_maxseq", "resource limits"),
                ("OFF_cap", "resource limits"),
                ("OFF_pool", "resource limits"),
                ("ON_capacity", "actual ON physical capacity"),
                ("ON_context", "resource limits"),
                ("ON_maxseq", "resource limits"),
                ("ON_cap", "resource limits"),
                ("ON_pool", "resource limits"),
                ("ON_source", "source contracts differ"),
                ("ON_eos", "EOS contract changed"),
                ("ON_second_resources", "resource limits"),
            )
        ]
        for reference_budget, cap, damage, error in cases:
            with (
                self.subTest(reference=reference_budget, cap=cap, damage=damage),
                tempfile.TemporaryDirectory() as directory,
            ):
                root, calls = Path(directory), []
                changes = (
                    {}
                    if cap == 48
                    else {"reference_budget": reference_budget, "hard_budget_cap": cap, "budgets": [15, 24]}
                )
                plan, args = self.plan_fixture(root, **changes)
                if cap < 48 or damage in ("OFF_pool", "ON_pool"):
                    plan["num_gpu_blocks"] = 2000
                args.plan.write_text(json.dumps(plan))
                args.run = True
                signature = {f"unit-{i}": ([7], [42, 151645], "unit", "stop", None) for i in range(8)}

                def launch(
                    argv,
                    output,
                    remaining,
                    journal,
                    *,
                    calls=calls,
                    damage=damage,
                    reference_budget=reference_budget,
                    cap=cap,
                    root=root,
                    plan=plan,
                ):
                    calls.append(argv)
                    role = argv[argv.index("--amtb") + 1]
                    if role == "ON" and damage is None:
                        raise RuntimeError("CPU_STOP_AFTER_ON_ARGV")
                    actual = identity()
                    actual["resource_limits"].update(
                        max_num_seqs=4,
                        max_tree_budget=reference_budget if role == "OFF" else cap,
                        num_blocks=1000 if role == "OFF" else 2000,
                    )
                    capacity = reference_budget if role == "OFF" else 48
                    eos = [151645]
                    if damage == f"{role}_capacity":
                        capacity = 32
                    if plan.get("num_gpu_blocks") is not None:
                        actual["resource_limits"]["num_blocks"] = plan["num_gpu_blocks"]
                    if damage == f"{role}_pool":
                        actual["resource_limits"]["num_blocks"] += 1
                    for field, key in (
                        ("context", "max_model_len"),
                        ("maxseq", "max_num_seqs"),
                        ("cap", "max_tree_budget"),
                    ):
                        if damage == f"{role}_{field}":
                            actual["resource_limits"][key] += 1
                    if role == "ON" and damage == "ON_source":
                        actual["backend_revision"] = "different-source"
                    if role == "ON" and damage == "ON_eos":
                        eos = [151643]
                    if len(calls) == 3 and damage == "ON_second_resources":
                        actual["resource_limits"]["num_blocks"] += 1
                    snapshot = [{"rank": r, "continuous_lifecycle": {}} for r in (0, 1)]
                    service = {
                        "band": "low",
                        "request_file_sha256": self.collector.common.digest(root / "requests.json"),
                        "complete_hot_wall_s": 1.0,
                        "runtime_before_by_TP": snapshot,
                        "retirement": {"both_TP_drain": snapshot},
                    }
                    return {
                        "loaded_worker_identity": [
                            {
                                "rank": r,
                                "physical_capacity": capacity,
                                "amtb": role,
                                "profile": "continuous_v2" if role == "ON" else None,
                                "calibration_identity": copy.deepcopy(actual),
                            }
                            for r in (0, 1)
                        ],
                        "eos_identity": {"effective_ids": eos},
                        "load_plan": [],
                        "warmup_services": [service],
                        "services": [service],
                        "cold_load_and_ready_s": 0.1,
                    }

                with (
                    patch.object(Path, "is_file", return_value=True),
                    patch.object(self.collector, "launch", side_effect=launch),
                    patch.object(self.collector, "output_signature", return_value=(signature, True)),
                    patch.object(self.collector, "native_drained", return_value=True),
                    patch.object(self.collector, "hist_delta", return_value={}),
                    self.assertRaisesRegex((ValueError, RuntimeError), error),
                ):
                    self.collector.collect(args)
                self.assertEqual(calls[0][calls[0].index("--native-budget") + 1], str(reference_budget))
                self.assertNotIn("--hard-budget-cap", calls[0])
                if plan.get("num_gpu_blocks") is not None:
                    self.assertEqual(calls[0][calls[0].index("--num-gpu-blocks") + 1], str(plan["num_gpu_blocks"]))
                if len(calls) > 1:
                    self.assertEqual(
                        calls[1][calls[1].index("--num-gpu-blocks") + 1],
                        str(plan.get("num_gpu_blocks", 998)),
                    )
                    self.assertEqual(calls[1][calls[1].index("--native-budget") + 1], "48")
                    self.assertEqual(calls[1][calls[1].index("--hard-budget-cap") + 1], str(cap))
                    self.assertEqual(calls[1][calls[1].index("--fixed-budget") + 1], "15")
                    if plan.get("num_gpu_blocks") is not None:
                        self.assertEqual(calls[1][calls[1].index("--num-gpu-blocks") + 1], str(plan["num_gpu_blocks"]))
                self.assertFalse((args.output / "profile.json").exists())
                if cap == 48 and damage is None:
                    state = json.loads((args.output / "collection_state.json").read_text())
                    self.assertEqual(state["calibration_pool"]["native_reference_num_gpu_blocks"], 1000)
                    self.assertEqual(state["calibration_pool"]["resolved_num_gpu_blocks"], 998)
                    self.assertEqual(state["runs"][0]["actual_identity"]["resource_limits"]["num_blocks"], 1000)

    def test_dry_plan_and_model_call_bound_do_not_load_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "requests.json").write_text(json.dumps([{"group": f"unit-{i}"} for i in range(8)]))
            plan = {
                "model": "unit-test-model",
                "draft": "unit-test-draft",
                "context": 2048,
                "max_num_seqs": 8,
                "fallback_budget": 15,
                "loads": [
                    {
                        "requests": "requests.json",
                        "concurrency": 4,
                        "band": {"name": "low", "min_rows": 1, "max_rows": 4, "max_context": 2048},
                    }
                ],
            }
            filename = root / "plan.json"
            filename.write_text(json.dumps(plan))
            args = SimpleNamespace(
                plan=filename,
                output=root / "not-created",
                run=False,
                max_model_loads=5,
                max_seconds=5,
                max_services=10,
                relative_tolerance=0.02,
            )
            with patch.object(self.collector, "launch", side_effect=AssertionError("Unexpected model load")):
                result = self.collector.collect(args)
                self.assertFalse(result["model_loaded"])
                self.assertEqual(result["model_loads"], 5)
                self.assertFalse(args.output.exists())
                args.max_model_loads = 4
                with self.assertRaisesRegex(ValueError, "model-load bound"):
                    self.collector.collect(args)
                args.max_model_loads = 5
                plan["context"] = 1024
                plan["loads"][0]["band"]["max_context"] = 1024
                filename.write_text(json.dumps(plan))
                for run in (False, True):
                    args.run = run
                    with self.subTest(run=run), self.assertRaisesRegex(ValueError, "context2048"):
                        self.collector.collect(args)
                self.assertFalse(args.output.exists())

    def test_strict_ids_and_eos_are_separate_from_csv_answer(self):
        oracle = self.collector.common.oracle_module()
        prompt = oracle.PREFIX + "000000000001,Oslo,Basic,Create\n000000000002,Rome,Pro,Renew"
        inputs = [{"group": "unit-request", "text": prompt, "sampling": {"max_tokens": 64}}]
        service = {
            "completed": True,
            "client_outstanding_ids": [],
            "requests": [
                {
                    "group": "unit-request",
                    "rendered_input_ids": [7, 8],
                    "output": {
                        "finished": True,
                        "input_token_ids": [7, 8],
                        "outputs": [
                            {
                                "output_token_ids": [42, 151645],
                                "text": oracle.expected_csv(prompt),
                                "finish_reason": "stop",
                                "stop_reason": None,
                            }
                        ],
                    },
                }
            ],
        }
        reference, passed = self.collector.output_signature(service, inputs, {151645})
        self.assertTrue(passed)
        changed = copy.deepcopy(service)
        changed["requests"][0]["output"]["outputs"][0]["output_token_ids"] = [43, 151645]
        _, passed = self.collector.output_signature(changed, inputs, {151645}, reference)
        self.assertFalse(passed)
        changed["requests"][0]["output"]["outputs"][0]["output_token_ids"] = [151645, 42]
        _, passed = self.collector.output_signature(changed, inputs, {151645})
        self.assertFalse(passed)

    def test_real_cpu_child_deadline_stops_only_its_owned_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root, journal = Path(directory), {}
            with self.assertRaises(TimeoutError):
                self.collector.launch([sys.executable, "-c", "import time; time.sleep(5)"], root, 0.03, journal)
            self.assertEqual(journal["status"], "deadline_exceeded")
            with self.assertRaises(ProcessLookupError):
                os.killpg(journal["pgid"], 0)

    def test_exited_cpu_parent_cleans_live_descendants_before_reaping(self):
        def live_group(pgid):
            result = []
            for filename in Path("/proc").glob("[0-9]*/stat"):
                try:
                    fields = filename.read_text().rsplit(")", 1)[1].split()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if int(fields[2]) == pgid and fields[0] not in ("Z", "X"):
                    result.append(int(filename.parent.name))
            return result

        child = (
            "import os,sys,time; from pathlib import Path; "
            "Path(sys.argv[2]).write_text(str(os.getpid())); "
            "\nwhile Path(sys.argv[1]).exists(): time.sleep(0.01)"
        )
        parent = (
            "import os,subprocess,sys,time; from pathlib import Path; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}, sys.argv[1], sys.argv[2]]); "
            "\nwhile not Path(sys.argv[2]).exists(): time.sleep(0.01)"
            "\nos._exit(int(sys.argv[3]))"
        )
        for code in (7, 0):
            with self.subTest(exit_code=code), tempfile.TemporaryDirectory() as directory:
                root, journal = Path(directory), {}
                sentinel, ready = root / "keep-child-alive", root / "child-ready"
                sentinel.write_text("test-owned CPU child")
                (root / "service").mkdir()
                (root / "service/raw_results.json").write_text('{"unit": true}')
                try:
                    argv = [sys.executable, "-c", parent, str(sentinel), str(ready), str(code)]
                    if code:
                        with self.assertRaisesRegex(ValueError, "Calibration model process failed"):
                            self.collector.launch(argv, root, 5, journal)
                    else:
                        self.assertEqual(self.collector.launch(argv, root, 5, journal), {"unit": True})
                    self.assertTrue(ready.exists())
                    self.assertEqual(journal["exit_code"], code)
                    deadline = time.monotonic() + 1
                    while live_group(journal["pgid"]) and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertFalse(live_group(journal["pgid"]))
                finally:
                    # A failed regression must also let its own CPU child exit,
                    # without signalling a group after its leader was reaped.
                    sentinel.unlink(missing_ok=True)
                    deadline = time.monotonic() + 1
                    while live_group(journal.get("pgid")) and time.monotonic() < deadline:
                        time.sleep(0.01)

    def test_parent_termination_and_keyboard_interrupt_drain_cpu_child(self):
        # Each wrapper owns one real CPU child in a distinct session. Signal
        # only the wrapper, reproducing an outer launcher's cleanup boundary.
        script = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(_ROOT / 'benchmarks/amtb')!r}); "
            "import collect_budget_calibration as c; "
            "c.launch([sys.executable, '-c', 'import time; time.sleep(30)'], Path(sys.argv[1]), 20, {})"
        )
        for interrupt in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signal=interrupt), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                wrapper = subprocess.Popen([sys.executable, "-B", "-c", script, directory], stderr=subprocess.PIPE)
                try:
                    deadline = time.monotonic() + 5
                    while not (root / "process.json").exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue((root / "process.json").exists())
                    os.kill(wrapper.pid, interrupt)
                    wrapper.communicate(timeout=5)
                    self.assertNotEqual(wrapper.returncode, 0)
                    journal = json.loads((root / "process.json").read_text())
                    self.assertEqual(journal["status"], "interrupted")
                    with self.assertRaises(ProcessLookupError):
                        os.killpg(journal["pgid"], 0)
                finally:
                    if wrapper.poll() is None:
                        wrapper.terminate()
                        wrapper.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
