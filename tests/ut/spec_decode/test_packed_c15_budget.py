# SPDX-License-Identifier: Apache-2.0
"""Finite host contracts only; no NPU correctness or performance claim."""

import ast
import copy
import importlib.util
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = load("_packed_c15_profile", TREE / "calibration_profile.py")
B = load("_packed_c15_budget", TREE / "adaptive_budget.py")
fixtures = load("_packed_c15_fixtures", ROOT / "tests/ut/spec_decode/test_adaptive_tree_budget.py")
cal = load("_packed_c15_cal_fixtures", ROOT / "tests/ut/spec_decode/test_tree_budget_calibration.py")


def profile():
    identity = cal.identity()
    identity["resource_limits"]["max_tree_budget"] = 15
    caps = C.tree_backend().capabilities(15, lifecycle_profile=C.PACKED_C15_PROFILE)
    band = C.LoadBand("complete-service", 1, 8, 2048)
    samples = [
        C.BudgetMeasurement(band.name, n, "same-input", 1.0 if n == 7 else 0.9, 10, 1, 1, True, 1, n, 15)
        for n in (7, 15)
    ]
    base, _ = C.calibrate_profile(identity, caps, [band], samples, fallback_budget=15)
    return replace(base, online_policy=C.PackedLoadBudgetPolicy(15, 7, 5, 2))


class TestPackedC15Budget(unittest.TestCase):
    def controller(self, fixed=None):
        p = profile()
        result = B.ContinuousTreeBudget(
            15 if fixed is None else fixed,
            capabilities=p.capabilities,
            lifecycle_profile=C.PACKED_C15_PROFILE,
            initial_budget=15,
        )
        result.configure_capacity(2503)
        if fixed is None:
            result.profile = C.BudgetProfile.from_dict(p.to_dict(), json.loads(p.identity_json), p.capabilities)
        return result

    def step(self, controller, mapping, residents, *, prefill=False, waiting=0, pressure=False, exact=True):
        batch = fixtures.batch(mapping, prefill=prefill)
        batch.amtb_waiting_prefills, batch.amtb_admission_pressure = waiting, pressure
        batch.seq_lens_np, batch.seq_lens_host_exact = [64] * len(mapping), exact
        batch.num_draft_tokens_per_req = [0 if prefill else controller._publications[req][0] for req in mapping]
        controller.observe_consumed(batch)
        decision = controller.begin(batch, residents, set(), set(controller._publications))
        controller.mark_built(batch.num_reqs, 15)
        controller.complete()
        controller.publish(batch, residents, skipped=False)
        return decision.budget

    def populated(self):
        controller, residents = self.controller(), {}
        for index in range(5):
            req = f"r{index}"
            residents[req] = index
            self.assertEqual(self.step(controller, {req: index}, residents, prefill=True), 15)
        return controller, residents

    def test_schema_and_measured_actions_without_fabricating_winners(self):
        p = profile()
        self.assertEqual(p.to_dict()["schema_version"], 3)
        self.assertEqual(set(p.measured_budgets), {7, 15})
        self.assertTrue(all(rule.budget == 15 for rule in p.rules))
        self.assertEqual(p.choose(None, None, 64, (7, 15)), 15)
        self.assertEqual(C.BudgetProfile.from_dict(p.to_dict(), json.loads(p.identity_json), p.capabilities), p)
        for field, value in (("default_budget", 7), ("minimum_requests", 4), ("minimum_observations", True)):
            bad = copy.deepcopy(p.to_dict())
            bad["online_policy"][field] = value
            with self.assertRaises(ValueError):
                C.BudgetProfile.from_dict(bad, json.loads(p.identity_json), p.capabilities)
        wrong = copy.deepcopy(p.to_dict())
        wrong["schema_version"] = 2
        with self.assertRaises(ValueError):
            C.BudgetProfile.from_dict(wrong, json.loads(p.identity_json), p.capabilities)

    def test_shared_startup15_for_both_fixed_preferences(self):
        for fixed in (7, 15):
            controller, residents = self.controller(fixed), {"a": 0}
            self.assertEqual(self.step(controller, residents, residents, prefill=True), 15)
            self.assertEqual(controller._live_peaks, {"a": 15})
            self.assertEqual(self.step(controller, residents, residents), fixed)
            self.assertEqual(controller._live_peaks, {"a": 15})

    def test_high_load_two_observations_ignore_ordinary_waiting(self):
        controller, residents = self.populated()
        self.assertEqual(self.step(controller, residents, residents, waiting=2), 15)
        self.assertEqual(self.step(controller, residents, residents, waiting=7), 7)
        self.assertEqual(controller.confirmed_downshifts, 1)
        self.assertTrue(all(n == 15 for n in controller._live_peaks.values()))
        self.assertEqual(self.step(controller, residents, residents, pressure=True), 15)
        self.assertEqual(controller.confirmed_default_restores, 1)
        self.assertEqual(self.step(controller, residents, residents), 15)
        self.assertEqual(self.step(controller, residents, residents), 7)

    def test_unknown_pressure_or_sequence_state_cannot_authorize_narrowing(self):
        for pressure, exact in ((None, True), (True, True), (False, False)):
            controller, residents = self.populated()
            for _ in range(3):
                self.assertEqual(self.step(controller, residents, residents, pressure=pressure, exact=exact), 15)

    def test_retirement_slot_generation_and_low_load_reset(self):
        controller, residents = self.populated()
        self.step(controller, residents, residents)
        self.assertEqual(self.step(controller, residents, residents), 7)
        controller.on_requests_finished({"r4"})
        residents.pop("r4")
        self.assertEqual(self.step(controller, residents, residents), 15)
        residents["replacement"] = 4
        self.assertEqual(self.step(controller, {"replacement": 4}, residents, prefill=True), 15)
        self.assertEqual(controller._request_generations["replacement"], (4, 2))
        self.assertEqual(self.step(controller, residents, residents), 15)
        self.assertEqual(self.step(controller, residents, residents), 7)
        controller.on_requests_finished(set(residents))
        self.assertFalse(controller._live_slots or controller._request_generations or controller._publications)

    def test_actual_early_config_gate_rejects_packed_cap7_without_importing_model(self):
        path = ROOT / "vllm_ascend/ascend_config.py"
        cls = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "TreeSpecConfig"
        )
        method = copy.deepcopy(
            next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "validate_runtime")
        )
        # Execute the actual early startup/cap gate, before any model fields.
        method.body = method.body[:2] + [ast.Return(value=ast.Constant(value=None))]
        tree = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
            type_ignores=[],
        )
        namespace = {}
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
        check = namespace["validate_runtime"]
        with self.assertRaises(ValueError):
            check(SimpleNamespace(amtb_profile=C.PACKED_C15_PROFILE, amtb_max_budget=7), None)
        for name, cap in ((C.PACKED_C15_PROFILE, None), (C.PACKED_C15_PROFILE, 15), (C.SMALL_C15_PROFILE, 7)):
            check(SimpleNamespace(amtb_profile=name, amtb_max_budget=cap), None)

    def test_actual_builder_metadata_gate_accepts_only_the_declared_packed_shapes(self):
        path = ROOT / "vllm_ascend/ops/triton/spec_decode/tree/adaptive_tree.py"
        node = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "_validate_inputs"
        )
        namespace = {"torch": SimpleNamespace(int64="int64", int32="int32", float32="float32", bool="bool")}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        tensor = fixtures._MetadataTensor
        for rows in (1, 8):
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
            ids = tensor((rows, 15, 64), "int64")
            values, slots = tensor((rows, 15, 64, 32)), tensor((rows, 15, 64, 32), "int64")
            for n in (7, 15):
                self.assertTrue(
                    namespace["_validate_inputs"](
                        ids, values, slots, layout, n, allow_continuous_budget=True, capabilities=profile().capabilities
                    )
                )
            with self.assertRaises(ValueError):
                namespace["_validate_inputs"](ids, values, slots, layout, 7, allow_continuous_budget=True)


if __name__ == "__main__":
    unittest.main()
