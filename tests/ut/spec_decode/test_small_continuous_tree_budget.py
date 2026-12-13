# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C15 host contracts; these tests provide no device or service-speed evidence."""

import ast
import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = load("_small_calibration_cpu", TREE / "calibration_profile.py")
B = load("_small_budget_cpu", TREE / "adaptive_budget.py")
old = load("_small_budget_fixtures", ROOT / "tests/ut/spec_decode/test_adaptive_tree_budget.py")
calibration_tests = load("_small_calibration_fixtures", ROOT / "tests/ut/spec_decode/test_tree_budget_calibration.py")


def profile():
    identity = calibration_tests.identity()
    identity["resource_limits"]["max_tree_budget"] = 15
    caps = C.tree_backend().capabilities(15, lifecycle_profile=C.SMALL_C15_PROFILE)
    band = C.LoadBand("complete-service", 1, 8, 2048)
    measured = [C.BudgetMeasurement(band.name, n, "same-frozen-input", 1.0, 10, 1, 1, True, 1, n, 15) for n in (7, 15)]
    result, _ = C.calibrate_profile(identity, caps, [band], measured, fallback_budget=7)
    return replace(result, online_policy=C.OnlineBudgetPolicy(7, 15, 2))


class TestSmallContinuousBudget(unittest.TestCase):
    def test_actual_batch_fields_accept_the_model_runner_pressure_keyword(self):
        path = ROOT / "vllm_ascend/worker/v2/input_batch.py"
        source = ast.parse(path.read_text())
        original = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "AscendInputBatch")
        # Compile actual field declarations without importing torch or NPU code.
        fields_only = ast.ClassDef(
            name=original.name,
            bases=[],
            keywords=[],
            body=[copy.deepcopy(n) for n in original.body if isinstance(n, ast.AnnAssign)],
            decorator_list=[ast.Name(id="dataclass", ctx=ast.Load())],
        )
        tree = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fields_only],
            type_ignores=[],
        )
        namespace = {"dataclass": dataclass, "__name__": __name__}
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
        batch_type = namespace["AscendInputBatch"]
        runner = ast.parse((ROOT / "vllm_ascend/worker/v2/model_runner.py").read_text())
        calls = [
            n
            for n in ast.walk(runner)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "AscendInputBatch"
        ]
        self.assertTrue(any("amtb_admission_pressure" in {k.arg for k in n.keywords} for n in calls))
        for value in (None, False, True):
            self.assertIs(batch_type(amtb_admission_pressure=value).amtb_admission_pressure, value)

    def controller(self):
        result = B.ContinuousTreeBudget(
            7, capabilities=profile().capabilities, lifecycle_profile=C.SMALL_C15_PROFILE, initial_budget=7
        )
        result.configure_capacity(2176)
        result.profile = C.BudgetProfile.from_dict(
            profile().to_dict(), json.loads(profile().identity_json), profile().capabilities
        )
        return result

    def step(self, controller, mapping, residents, *, prefill=False, waiting=0, pressure=False, exact=True):
        current = old.batch(mapping, prefill=prefill)
        current.amtb_waiting_prefills, current.amtb_admission_pressure = waiting, pressure
        current.seq_lens_np, current.seq_lens_host_exact = [64] * len(mapping), exact
        current.num_draft_tokens_per_req = [0 if prefill else controller._publications[req][0] for req in mapping]
        controller.observe_consumed(current)
        decision = controller.begin(current, residents, set(), set(controller._publications))
        controller.mark_built(current.num_reqs, 15)
        controller.complete()
        controller.publish(current, residents, skipped=False)
        return decision.budget

    def test_live_downshift_and_slot_generation_reset(self):
        controller = self.controller()
        residents = {"a": 0}
        self.assertEqual(self.step(controller, residents, residents, prefill=True), 7)
        self.assertEqual(self.step(controller, residents, residents), 7)
        self.assertEqual(self.step(controller, residents, residents), 15)
        generation = controller._request_generations["a"]
        residents["b"] = 1
        self.assertEqual(self.step(controller, {"b": 1}, residents, prefill=True), 7)
        self.assertEqual(self.step(controller, residents, residents), 7)
        self.assertEqual(controller._request_generations["a"], generation)
        self.assertEqual(controller._live_peaks["a"], 15)
        controller.on_requests_finished({"b"})
        residents.pop("b")
        self.assertEqual(self.step(controller, residents, residents), 7)
        self.assertEqual(self.step(controller, residents, residents), 15)
        controller.on_requests_finished({"a"})
        self.assertFalse(
            controller._live_slots
            or controller._request_generations
            or controller._publications
            or controller._live_peaks
        )
        self.assertEqual(self.step(controller, residents, residents, prefill=True), 7)
        self.assertEqual(controller._request_generations["a"], (0, 2))
        self.assertEqual(self.step(controller, residents, residents), 7)

    def test_unknown_host_state_cannot_authorize_growth(self):
        for waiting, pressure, exact in ((None, False, True), (1, False, True), (0, None, True), (0, False, False)):
            controller = self.controller()
            residents = {"a": 0}
            self.step(controller, residents, residents, prefill=True)
            for _ in range(3):
                self.assertEqual(
                    self.step(controller, residents, residents, waiting=waiting, pressure=pressure, exact=exact), 7
                )
        # A live hard cap still dominates a fully confirmed promotion.
        controller = self.controller()
        controller.hard_budget_limit = 7
        residents = {"a": 0}
        self.step(controller, residents, residents, prefill=True)
        for _ in range(3):
            self.assertEqual(self.step(controller, residents, residents), 7)

    def test_profile_schema_identity_and_action_guards(self):
        good = profile()
        identity = json.loads(good.identity_json)
        self.assertEqual(good.to_dict()["schema_version"], 2)
        self.assertEqual(replace(good, online_policy=None).to_dict()["schema_version"], 1)
        self.assertEqual(good.choose(1, False, 64, (7, 15)), 7)
        for field, value in (("upshift_budget", 7), ("minimum_observations", True), ("minimum_observations", 3)):
            bad = good.to_dict()
            bad["online_policy"][field] = value
            with self.assertRaises(ValueError):
                C.BudgetProfile.from_dict(bad, identity, good.capabilities)
        for changes in (
            {"schema_version": 1},
            {"measured_budgets": [7]},
            {"fallback_budget": 15},
            {"waiting_decode_budget": 15},
        ):
            bad = {**good.to_dict(), **changes}
            with self.assertRaises(ValueError):
                C.BudgetProfile.from_dict(bad, identity, good.capabilities)
        changed = copy.deepcopy(identity)
        changed["workload"] = "another-workload"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            C.BudgetProfile.from_dict(good.to_dict(), changed, good.capabilities)
        with self.assertRaises(ValueError):
            C.tree_backend().capabilities(48, lifecycle_profile=C.SMALL_C15_PROFILE)
        with self.assertRaises(ValueError):
            B.ContinuousTreeBudget(7)
        self.assertEqual(C.tree_backend().capabilities(7).budgets, (7,))

    def test_actual_kernel_input_guard_preserves_declared_top32(self):
        path = ROOT / "vllm_ascend/ops/triton/spec_decode/tree/adaptive_tree.py"
        node = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "_validate_inputs"
        )
        torch = SimpleNamespace(int64="int64", int32="int32", float32="float32", bool="bool")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        tensor = old._MetadataTensor
        for rows in (1, 8):
            ids = tensor((rows, 15, 64), "int64")
            values, slots = tensor((rows, 15, 64, 32)), tensor((rows, 15, 64, 32), "int64")
            layout = SimpleNamespace(
                **{
                    name: tensor(shape, dtype)
                    for name, shape, dtype in (
                        ("tokens", (rows, 15), "int64"),
                        ("depths", (rows, 15), "int32"),
                        ("parents", (rows, 15), "int32"),
                        ("num_nodes", (rows,), "int32"),
                        ("visibility", (rows, 15, 15), "bool"),
                        ("first_child", (rows, 16), "int32"),
                        ("next_sibling", (rows, 16), "int32"),
                    )
                }
            )
            for n in (7, 15):
                self.assertTrue(
                    namespace["_validate_inputs"](
                        ids, values, slots, layout, n, allow_continuous_budget=True, capabilities=profile().capabilities
                    )
                )
            with self.assertRaises(ValueError):
                namespace["_validate_inputs"](ids, values, slots, layout, 7, allow_continuous_budget=True)
            with self.assertRaises(ValueError):
                namespace["_validate_inputs"](
                    ids,
                    tensor((rows, 15, 64, 64)),
                    slots,
                    layout,
                    7,
                    allow_continuous_budget=True,
                    capabilities=profile().capabilities,
                )


class TestSmallCalibrationCollector(unittest.TestCase):
    def test_failed_complete_service_keeps_denominator_and_stops_next_model(self):
        fixture = calibration_tests.TestCalibrationCollector
        fixture.setUpClass()
        collector, calls = fixture.collector, []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, args = fixture.plan_fixture(
                root,
                lifecycle_profile=C.SMALL_C15_PROFILE,
                storage_capacity=15,
                budgets=[7, 15],
                fallback_budget=7,
                reference_budget=15,
                hard_budget_cap=15,
                num_gpu_blocks=1000,
            )
            args.plan.write_text(json.dumps(plan))
            args.run = True
            identity = calibration_tests.identity()
            identity["resource_limits"].update(max_num_seqs=4, max_tree_budget=15, num_blocks=1000)
            signature = {f"unit-{i}": ([7], [42, 151645], "unit", "stop", None) for i in range(8)}

            def launch(argv, output, remaining, journal):
                calls.append(argv)
                role = argv[argv.index("--amtb") + 1]
                snapshots = [{"rank": rank, "continuous_lifecycle": {}} for rank in (0, 1)]
                service = dict(
                    band="low",
                    complete_hot_wall_s=1.25,
                    request_file_sha256=collector.common.digest(root / "requests.json"),
                    runtime_before_by_TP=snapshots,
                    retirement={"both_TP_drain": snapshots},
                )
                return dict(
                    loaded_worker_identity=[
                        dict(
                            rank=rank,
                            physical_capacity=15,
                            amtb=role,
                            profile=C.SMALL_C15_PROFILE if role == "ON" else None,
                            calibration_identity=copy.deepcopy(identity),
                        )
                        for rank in (0, 1)
                    ],
                    eos_identity={"effective_ids": [151645]},
                    load_plan=[],
                    warmup_services=[dict(service)],
                    services=[dict(service, damaged=(role == "ON"))],
                    cold_load_and_ready_s=0.1,
                )

            def signature_check(service, *args):
                return signature, not service.get("damaged", False)

            with (
                patch.object(collector, "launch", side_effect=launch),
                patch.object(collector, "output_signature", side_effect=signature_check),
                patch.object(collector, "native_drained", return_value=True),
                patch.object(collector, "hist_delta", return_value={"1/7": 1}),
                self.assertRaisesRegex(ValueError, "C15 calibration failed"),
            ):
                collector.collect(args)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[-1][calls[-1].index("--fixed-budget") + 1], "7")
            partial = json.loads((args.output / "measurements.partial.json").read_text())
            self.assertEqual(partial["measurements"][0]["wall_seconds"], 1.25)
            self.assertFalse(partial["measurements"][0]["correctness_passed"])
            self.assertFalse((args.output / "profile.json").exists())

    def test_actual_preflight_accepts_c15_and_rejects_mixed_contracts(self):
        fixture = calibration_tests.TestCalibrationCollector
        fixture.setUpClass()
        collector = fixture.collector
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, args = fixture.plan_fixture(
                root,
                lifecycle_profile=C.SMALL_C15_PROFILE,
                storage_capacity=15,
                budgets=[7, 15],
                fallback_budget=7,
                reference_budget=15,
                hard_budget_cap=15,
                online_policy={"anchor_budget": 7, "upshift_budget": 15, "minimum_observations": 2},
            )
            args.plan.write_text(json.dumps(plan))
            with patch.object(collector, "launch", side_effect=AssertionError("No model may start in CPU preflight")):
                result = collector.collect(args)
                self.assertEqual(
                    (result["storage_capacity"], result["budgets"], result["pool_resolution"]),
                    (15, [7, 15], "native_reference15"),
                )
                self.assertFalse(result["model_loaded"])
                for changes in (
                    {"storage_capacity": 48},
                    {"live_reclaim": True},
                    {"budgets": [7]},
                    {"online_policy": {"anchor_budget": 7, "upshift_budget": 15, "minimum_observations": 3}},
                ):
                    args.plan.write_text(json.dumps({**plan, **changes}))
                    with self.assertRaises(ValueError):
                        collector.collect(args)


if __name__ == "__main__":
    unittest.main()
