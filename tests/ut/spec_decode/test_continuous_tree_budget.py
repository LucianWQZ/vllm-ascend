# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Continuous lifecycle host invariants; model equivalence is tested separately."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


budget = load("_continuous_budget_cpu", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/adaptive_budget.py")
previous = load("_continuous_budget_fixture", ROOT / "tests/ut/spec_decode/test_adaptive_tree_budget.py")
runtime = load("_continuous_runtime_profile", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/runtime_profile.py")
calibration = load("_continuous_calibration", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/calibration_profile.py")
stock = load("_continuous_reservation_fixture", ROOT / "tests/ut/core/test_amtb_reservation.py")


class TestContinuousTreeBudget(unittest.TestCase):
    def publish(self, controller, current, residents, cached=()):
        decision = controller.begin(current, residents, set(), set(cached))
        controller.mark_built(current.num_reqs, 48)
        controller.complete()
        controller.publish(current, residents, skipped=False)
        return decision

    def calibrated_waiting_case(self):
        fixture = load("_waiting_calibration_fixture", ROOT / "tests/ut/spec_decode/test_tree_budget_calibration.py")
        controller = budget.ContinuousTreeBudget()
        controller.configure_capacity(2176)
        bands = (calibration.LoadBand("small", 1, 4, 2048), calibration.LoadBand("large", 5, 8, 2048))
        measurements = [
            calibration.BudgetMeasurement(
                band.name, n, "same-input", 1.0 if n == preferred else 2.0, 160, 8, 8, True, rows, n, 48
            )
            for band, rows, preferred in ((bands[0], 4, 48), (bands[1], 8, 15))
            for n in (15, 24, 32, 48)
        ]
        identity = fixture.identity()
        identity["resource_limits"]["num_blocks"] = 2176
        controller.profile, _ = calibration.calibrate_profile(
            identity, calibration.megatree_capabilities(48), bands, measurements, fallback_budget=15
        )
        residents = {"long": 0}
        self.publish(controller, previous.batch(residents, prefill=True), residents)
        current = previous.batch(residents)
        current.seq_lens_np = [64]
        return controller, current, residents

    def test_native_finish_retires_ownership_before_next_proposal(self):
        controller = budget.ContinuousTreeBudget(32)
        controller.configure_capacity(2176)
        residents = {"reused-id": 0}
        self.publish(controller, previous.batch(residents, prefill=True), residents)
        self.publish(controller, previous.batch(residents), residents, residents)
        self.assertEqual(controller._live_peaks, {"reused-id": 32})
        controller.on_requests_finished({"reused-id"})
        for mapping in (
            controller._live_slots,
            controller._request_generations,
            controller._publications,
            controller._live_peaks,
        ):
            self.assertEqual(mapping, {})
        self.assertEqual(controller._slot_generations, {0: 1})
        self.publish(controller, previous.batch(residents, prefill=True), residents)
        self.assertEqual(controller._request_generations, {"reused-id": (0, 2)})
        self.assertEqual(controller._live_peaks, {"reused-id": 15})

    def test_native_finish_preserves_other_resident_and_rejects_old_tree(self):
        controller = budget.ContinuousTreeBudget()
        self.publish(controller, previous.batch({"a": 0}, prefill=True), {"a": 0})
        self.publish(controller, previous.batch({"b": 1}, prefill=True), {"a": 0, "b": 1}, {"a"})
        old = previous.batch({"a": 0})
        old.num_draft_tokens_per_req = [15]
        controller.on_requests_finished({"a", "unknown"})
        self.assertEqual(controller._live_slots, {"b": 1})
        self.assertEqual(set(controller._publications), {"b"})
        with self.assertRaisesRegex(RuntimeError, "unknown tree"):
            controller.observe_consumed(old)

    def test_native_finish_during_build_fails_before_forgetting_owner(self):
        controller = budget.ContinuousTreeBudget()
        residents = {"a": 0}
        self.publish(controller, previous.batch(residents, prefill=True), residents)
        controller.begin(previous.batch(residents), residents, set(), {"a"})
        with self.assertRaisesRegex(RuntimeError, "unfinished proposal"):
            controller.on_requests_finished({"a"})
        self.assertEqual(controller._live_slots, residents)
        self.assertTrue(controller.failed)

    def test_actual_waiting_and_unknown_use_fallback_without_releasing_peaks(self):
        for waiting in (0, 1, 7, None, "missing"):
            with self.subTest(waiting=waiting):
                controller, current, residents = self.calibrated_waiting_case()
                if waiting != "missing":
                    current.amtb_waiting_prefills = waiting
                decision = self.publish(controller, current, residents, residents)
                self.assertEqual(decision.budget, 15)
                if waiting == 0:
                    self.assertEqual(self.publish(controller, current, residents, residents).budget, 48)
                self.assertEqual(controller.capacity_fallbacks, 0)
                self.assertFalse(controller.draft_capacity_limited)
                self.assertEqual(controller.proposal_transitions[-1][-1], None if waiting == "missing" else waiting)
        controller, current, residents = self.calibrated_waiting_case()
        current.amtb_waiting_prefills = 0
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 48)
        unknown = previous.batch(residents)
        unknown.seq_lens_np = [64]
        self.assertEqual(self.publish(controller, unknown, residents, residents).budget, 15)
        self.assertIsNone(controller.proposal_transitions[-1][-1])
        current.amtb_waiting_prefills = 1
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        self.assertEqual(controller._live_peaks, {"long": 48})
        controller.feasible_budgets = lambda request_ids: ()
        with self.assertRaisesRegex(RuntimeError, "No legal resident budget"):
            controller.begin(current, residents, set(), set(residents))

    def test_invalid_waiting_rejected_and_fixed_controls_ignore_valid_pressure(self):
        for waiting in (True, -1, 1.0, "1"):
            with self.subTest(waiting=waiting):
                controller, current, residents = self.calibrated_waiting_case()
                current.amtb_waiting_prefills = waiting
                with self.assertRaisesRegex(RuntimeError, "waiting-prefill"):
                    controller.begin(current, residents, set(), set(residents))
        for waiting in (None, 0, 1, 7):
            with self.subTest(fixed_waiting=waiting):
                current = previous.batch({"long": 0})
                current.amtb_waiting_prefills = waiting
                fixed = budget.ContinuousTreeBudget(48)
                fixed.configure_capacity(2176)
                self.publish(fixed, previous.batch({"long": 0}, prefill=True), {"long": 0})
                self.assertEqual(self.publish(fixed, current, {"long": 0}, {"long"}).budget, 48)
                self.assertEqual((fixed.upshift_holds, fixed.confirmed_upshifts), (0, 0))

    def test_calibrated_upshift_needs_two_stable_decode_proposals_and_pressure_resets(self):
        controller, current, residents = self.calibrated_waiting_case()
        current.amtb_waiting_prefills = 0
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 48)
        current.amtb_waiting_prefills = 1
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        current.amtb_waiting_prefills = 0
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        current.amtb_waiting_prefills = None
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        current.amtb_waiting_prefills = 0
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 48)
        self.assertEqual((controller.upshift_holds, controller.confirmed_upshifts), (3, 2))
        self.assertEqual(controller._live_peaks, {"long": 48})

    def test_join_and_preference_changes_reset_upshift_but_capacity_downshift_is_immediate(self):
        controller, current, residents = self.calibrated_waiting_case()
        current.amtb_waiting_prefills = 0
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        residents["new"] = 1
        prefill = previous.batch({"new": 1}, prefill=True)
        prefill.amtb_waiting_prefills = 0
        prefill.seq_lens_np = [32]
        self.assertEqual(self.publish(controller, prefill, residents, {"long"}).budget, 15)
        current = previous.batch(residents)
        current.amtb_waiting_prefills, current.seq_lens_np = 0, [64, 64]
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        # The same request set may be presented in another row order.
        reordered = previous.batch(dict(reversed(tuple(residents.items()))))
        reordered.amtb_waiting_prefills, reordered.seq_lens_np = 0, [64, 64]
        self.assertEqual(self.publish(controller, reordered, residents, residents).budget, 48)
        controller.hard_budget_limit = 15
        self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
        self.assertEqual(controller._live_peaks, {"long": 48, "new": 48})
        controller.hard_budget_limit = 48
        with patch.object(
            calibration.BudgetProfile,
            "_choose_with_preference",
            side_effect=((32, 48), (32, 32), (32, 32)),
        ):
            self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
            self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
            self.assertEqual(self.publish(controller, current, residents, residents).budget, 32)

    def test_join_keeps_older_publication_and_reuses_only_retired_slot(self):
        controller = budget.ContinuousTreeBudget()
        self.publish(controller, previous.batch({"long": 0}, prefill=True), {"long": 0})
        first = self.publish(controller, previous.batch({"long": 0}), {"long": 0}, ("long",))
        residents = {"long": 0, "short": 1}
        self.publish(controller, previous.batch({"short": 1}, prefill=True), residents, ("long",))
        self.assertTrue(controller.publication_matches("long", 15, 0, first.generation))
        self.publish(controller, previous.batch(residents), residents, residents)
        residents = {"long": 0, "replacement": 1}
        self.publish(controller, previous.batch({"replacement": 1}, prefill=True), residents, ("long",))
        self.assertEqual(controller._request_generations["replacement"], (1, 2))
        self.assertNotIn("short", controller._publications)
        self.assertEqual((controller.joined_prefills, controller.slot_reuses), (2, 1))

    def test_live_slot_change_and_decode_without_prefill_are_rejected(self):
        controller = budget.ContinuousTreeBudget()
        self.publish(controller, previous.batch({"long": 0}, prefill=True), {"long": 0})
        with self.assertRaisesRegex(RuntimeError, "changed its native slot"):
            controller.begin(previous.batch({"long": 1}), {"long": 1}, set(), {"long"})
        controller = budget.ContinuousTreeBudget()
        with self.assertRaisesRegex(RuntimeError, "completed prefill"):
            controller.begin(previous.batch({"foreign": 0}), {"foreign": 0}, set(), set())

    def test_decode_preference_obeys_capacity_and_keeps_prefill_narrow(self):
        controller = budget.ContinuousTreeBudget(32)
        controller.configure_capacity(2025)
        residents = {}
        for index in range(8):
            req = f"r{index}"
            residents[req] = index
            decision = self.publish(
                controller, previous.batch({req: index}, prefill=True), residents, set(residents) - {req}
            )
            self.assertEqual(decision.budget, 15)
        self.assertEqual(self.publish(controller, previous.batch(residents), residents, residents).budget, 15)
        tail = {req: residents[req] for req in list(residents)[-4:]}
        self.assertEqual(self.publish(controller, previous.batch(tail), tail, tail).budget, 32)
        self.assertEqual(controller.prefill_histogram, {"1/15": 8})
        self.assertEqual(controller.decode_histogram, {"8/15": 1, "4/32": 1})
        consumed = previous.batch(tail, tokens=4 * 33)
        consumed.num_draft_tokens_per_req = [32] * 4
        controller.observe_consumed(consumed)
        self.assertEqual(controller.target_budget_histogram, {"4/32": 4})
        self.assertTrue(all(row[-1] == 32 for row in controller.last_consumed))
        self.assertEqual(controller.capacity_fallbacks, 1)

    def test_calibrated_capacity_fallbacks_use_one_lookup_and_actual_preference(self):
        fixture = load("_continuous_counter_fixture", ROOT / "tests/ut/spec_decode/test_tree_budget_calibration.py")
        for preferred, blocks, effective in ((32, 2025, 15), (48, 2500, 24), (24, 2500, 24)):
            with self.subTest(preferred=preferred, blocks=blocks):
                controller = budget.ContinuousTreeBudget()
                controller.configure_capacity(blocks)
                band = calibration.LoadBand("full", 1, 8, 2048)
                measurements = [
                    calibration.BudgetMeasurement(
                        "full", n, "same-input", 1.0 if n == preferred else 2.0, 160, 8, 8, True, 8, n, 48
                    )
                    for n in (15, 24, 32, 48)
                ]
                controller.profile, _ = calibration.calibrate_profile(
                    fixture.identity(), calibration.megatree_capabilities(48), (band,), measurements, fallback_budget=15
                )
                residents = {}
                for index in range(8):
                    req = f"r{index}"
                    residents[req] = index
                    current = previous.batch({req: index}, prefill=True)
                    current.seq_lens_np = [32]
                    self.assertEqual(self.publish(controller, current, residents, set(residents) - {req}).budget, 15)
                self.assertEqual(controller.capacity_fallbacks, 0)
                current = previous.batch(residents)
                current.seq_lens_np = [64] * 8
                current.amtb_waiting_prefills = 0
                with patch.object(
                    calibration.LoadBand, "matches", autospec=True, side_effect=calibration.LoadBand.matches
                ) as matches:
                    self.assertEqual(self.publish(controller, current, residents, residents).budget, 15)
                    self.assertEqual(self.publish(controller, current, residents, residents).budget, effective)
                    self.assertEqual(matches.call_count, 2)
                self.assertEqual(controller.capacity_fallbacks, 2 * int(effective < preferred))
                self.assertEqual(controller.draft_capacity_limited, effective < preferred)

    def test_unknown_pool_does_not_authorize_growth_and_wrong_consumption_fails(self):
        controller = budget.ContinuousTreeBudget(48)
        self.publish(controller, previous.batch({"long": 0}, prefill=True), {"long": 0})
        self.assertEqual(self.publish(controller, previous.batch({"long": 0}), {"long": 0}, ("long",)).budget, 15)
        current = previous.batch({"long": 0})
        current.num_draft_tokens_per_req = [32]
        with self.assertRaisesRegex(RuntimeError, "unknown tree"):
            controller.observe_consumed(current)

    def test_configured_slot_limit_is_the_actual_deployment_limit(self):
        controller = budget.ContinuousTreeBudget(max_requests=4)
        with self.assertRaisesRegex(RuntimeError, "mapping"):
            controller.begin(previous.batch({"bad": 4}, prefill=True), {"bad": 4}, set(), set())
        for invalid in (0, 9, True):
            with self.assertRaises(ValueError):
                budget.ContinuousTreeBudget(max_requests=invalid)

    def test_actual_proposal_kernel_publication_and_native_scheduler_across_join(self):
        chain = previous._production_chain(profile="continuous_v2")
        helper = previous.TestActualAdaptivePublication()
        residents = {"long": 0}
        helper.step(chain, residents, prefill=True)
        first = helper.consume(chain)
        self.assertEqual(first.req_ids, ["long"])
        self.assertEqual(len(first.draft_token_ids[0]), 15)
        residents["short"] = 1
        helper.step(chain, residents, prefill=True, batch_mapping={"short": 1})
        publication = helper.consume(chain)
        self.assertEqual(
            {req: len(ids) for req, ids in zip(publication.req_ids, publication.draft_token_ids)},
            {"long": 15, "short": 15},
        )
        helper.step(chain, residents)
        helper.consume(chain)
        chain.handler.discard("short")
        residents = {"long": 0, "replacement": 1}
        helper.step(chain, residents, prefill=True, batch_mapping={"replacement": 1})
        helper.consume(chain)
        self.assertTrue(all(call[1][10] == 15 and call[1][18] == 48 for call in chain.kernel.calls))
        self.assertEqual(chain.speculator.adaptive_budget.slot_reuses, 1)
        self.assertEqual(set(chain.scheduler.requests["long"].spec_token_ids), {-1})

    def test_continuous24_reaches_actual_builder_and_keeps_previous_tree_across_join(self):
        chain = previous._production_chain(profile="continuous_v2", fixed_budget=24)
        controller = chain.speculator.adaptive_budget
        controller.configure_capacity(2025)
        helper = previous.TestActualAdaptivePublication()
        residents = {"long": 0}
        helper.step(chain, residents, prefill=True)
        self.assertEqual(len(helper.consume(chain).draft_token_ids[0]), 15)
        helper.step(chain, residents)
        self.assertEqual(len(helper.consume(chain).draft_token_ids[0]), 24)
        self.assertEqual(chain.kernel.calls[-1][1][10], 24)
        self.assertEqual(chain.kernel.calls[-1][1][18], 48)
        old_publication = controller._publications["long"]
        residents["new"] = 1
        helper.step(chain, residents, prefill=True, batch_mapping={"new": 1})
        actual = helper.consume(chain)
        self.assertEqual(dict(zip(actual.req_ids, map(len, actual.draft_token_ids))), {"long": 24, "new": 15})
        self.assertEqual(controller._publications["long"], old_publication)
        consumed = previous.batch(residents, tokens=41)
        consumed.num_draft_tokens_per_req = [24, 15]
        controller.observe_consumed(consumed)
        self.assertEqual([row[-1] for row in controller.last_consumed], [24, 15])
        # A hard limit remains independent of the physical C48 buffer.
        controller.hard_budget_limit = 15
        current, _ = helper.step(chain, residents)
        self.assertEqual(current.num_reqs, 2)
        self.assertEqual(chain.kernel.calls[-1][1][10], 15)
        self.assertEqual(controller._live_peaks["long"], 24)
        self.assertEqual(
            [row[2:4] for row in controller.proposal_transitions],
            [(15, True), (24, False), (15, True), (15, False)],
        )
        current.num_draft_tokens_per_req = [15, 15]
        controller.observe_consumed(current)
        self.assertEqual(
            [[row[-1] for row in event[2]] for event in controller.consumption_transitions], [[24, 15], [15, 15]]
        )
        self.assertEqual(controller.consumption_transitions[0][2][0][3], old_publication[2])
        self.assertEqual(controller.proposal_transitions.maxlen, 64)
        self.assertEqual(controller.consumption_transitions.maxlen, 64)
        # The new mechanical action does not advertise C32/N24 support.
        controller.active = budget.BudgetDecision(100, 100, ("long",), (0,), 24)
        calls = len(chain.kernel.calls)
        with patch.dict(sys.modules, chain.modules), self.assertRaisesRegex(ValueError, "Unsupported logical"):
            chain.speculator.tree_builder.build(
                previous._MetadataTensor((1, 15, 64), "int64"),
                previous._MetadataTensor((1, 15, 64)),
                previous._MetadataTensor((1, 15, 256)),
                previous._MetadataTensor((1,), "int64"),
                helper.native_layout(1, 32),
            )
        self.assertEqual(len(chain.kernel.calls), calls)

    def test_same_width_slot_replacement_is_retained_in_bounded_evidence(self):
        chain = previous._production_chain(profile="continuous_v2", fixed_budget=15)
        controller = chain.speculator.adaptive_budget
        helper = previous.TestActualAdaptivePublication()
        residents = {"long": 0}
        helper.step(chain, residents, prefill=True)
        helper.consume(chain)
        residents["short"] = 1
        helper.step(chain, residents, prefill=True, batch_mapping={"short": 1})
        helper.consume(chain)
        self.assertEqual(controller.proposal_transitions[-1][4], (("short", 1, 1),))
        self.assertEqual(len(controller.proposal_transitions), 2)
        consumed = previous.batch(residents)
        consumed.num_draft_tokens_per_req = [15, 15]
        controller.observe_consumed(consumed)
        controller.observe_consumed(consumed)
        self.assertEqual(len(controller.consumption_transitions), 1)
        chain.handler.discard("short")
        residents = {"long": 0, "replacement": 1}
        helper.step(chain, residents, prefill=True, batch_mapping={"replacement": 1})
        helper.consume(chain)
        self.assertEqual(controller.proposal_transitions[-1][4], (("replacement", 1, 2),))
        self.assertEqual(len(controller.proposal_transitions), 3)
        consumed = previous.batch(residents)
        consumed.num_draft_tokens_per_req = [15, 15]
        controller.observe_consumed(consumed)
        self.assertEqual(len(controller.consumption_transitions), 2)
        self.assertEqual(controller.consumption_transitions[-1][2][1][:3], ("replacement", 1, 2))

    def test_intermediate_budget_is_capacity_constrained_and_unknown_actions_are_rejected(self):
        controller = budget.ContinuousTreeBudget(32)
        controller.configure_capacity(2199)
        residents = {}
        for slot in range(8):
            req = f"r{slot}"
            residents[req] = slot
            self.publish(controller, previous.batch({req: slot}, prefill=True), residents, set(residents) - {req})
        self.assertEqual(self.publish(controller, previous.batch(residents), residents, residents).budget, 24)
        controller.hard_budget_limit = 24
        self.assertEqual(controller.feasible_budgets(tuple(residents)), (15, 24))
        for invalid in (0, 16, 23, 25, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                budget.ContinuousTreeBudget(invalid)


class TestRuntimeProfileIdentity(unittest.TestCase):
    def test_physical_pair_requires_actual_bidirectional_sio(self):
        topology = "Phy-ID12 Phy-ID13\nPhy-ID12 X SIO\nPhy-ID13 SIO X\n"
        self.assertEqual(runtime.validate_sio_topology(topology, "12,13", 2), "tp2-local-SIO")
        for text, visible, tp in (
            (topology.replace("SIO", "HCCS_SW", 1), "12,13", 2),
            (topology, "14,15", 2),
            (topology, "12,12", 2),
            (topology, "12,13", 4),
        ):
            with self.assertRaises(ValueError):
                runtime.validate_sio_topology(text, visible, tp)

    def test_actual_identity_does_not_depend_on_the_measured_action(self):
        fake_config = ModuleType("vllm_ascend.ascend_config")
        tree_config = SimpleNamespace(amtb_max_budget=48, budget=48)
        fake_config.get_tree_spec_config = lambda config: tree_config
        fake_config.get_ascend_config = lambda: SimpleNamespace(target_numerics="native")
        model = lambda name: SimpleNamespace(
            model=name,
            revision=None,
            multimodal_config=None,
            hf_config=SimpleNamespace(to_dict=lambda: {"architecture": "qwen"}),
        )
        config = SimpleNamespace(
            model_config=model("target"),
            speculative_config=SimpleNamespace(draft_model_config=model("draft")),
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
        )
        config.model_config.dtype, config.model_config.max_model_len = "bfloat16", 2048
        modules = {"vllm_ascend.ascend_config": fake_config}
        for name in ("torch", "torch_npu", "triton", "vllm"):
            module = ModuleType(name)
            module.__version__ = "actual-version"
            modules[name] = module
        modules["torch"].npu = SimpleNamespace(get_device_name=lambda device: "Ascend910_9382")
        modules["vllm"].__file__ = importlib.util.find_spec("vllm").origin
        for name in (
            "vllm.v1.core.sched.scheduler",
            "vllm.v1.core.kv_cache_manager",
            "vllm.v1.core.single_type_kv_cache_manager",
            "vllm.v1.core.kv_cache_coordinator",
            "vllm.v1.worker.gpu.model_runner",
        ):
            modules[name] = SimpleNamespace(__file__=runtime.__file__)
        topology = "Phy-ID14 Phy-ID15\nPhy-ID14 X SIO\nPhy-ID15 SIO X\n"
        with (
            patch.dict(sys.modules, modules),
            patch.dict(runtime.os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "14,15"}),
            patch.object(runtime.subprocess, "run", return_value=SimpleNamespace(stdout=topology)) as probe,
            patch.object(runtime, "_cann_version", return_value="9.1.0/actual-build"),
            patch.object(runtime, "source_digest", wraps=runtime.source_digest) as hashes,
        ):
            identity = runtime.discover_deployment_identity(config, SimpleNamespace(num_blocks=2025), "npu:0")
            backend_files, core_files = (set(call.args[0]) for call in hashes.call_args_list[:2])
            self.assertIn(ROOT / "vllm_ascend/worker/v2/input_batch.py", backend_files)
            core_root = Path(modules["vllm"].__file__).parent
            for path in (
                "v1/engine/core.py",
                "v1/outputs.py",
                "v1/core/sched/output.py",
                "v1/worker/gpu/input_batch.py",
                "v1/worker/worker_base.py",
                "v1/executor/multiproc_executor.py",
                "distributed/device_communicators/shm_broadcast.py",
                "distributed/device_communicators/shm_tensor_arena.py",
            ):
                self.assertIn(core_root / path, core_files)
            self.assertEqual(
                identity["resource_limits"],
                dict(
                    max_tree_budget=48, max_model_len=2048, max_num_seqs=4, num_blocks=2025, live_reclaim_enabled=False
                ),
            )
            self.assertNotIn("fixed_budget", json.dumps(identity))
            self.assertEqual(probe.call_count, 1)
            changed = runtime.discover_deployment_identity(config, SimpleNamespace(num_blocks=1409), "npu:0")
            self.assertNotEqual(changed, identity)
            config.model_config.model = "another-target"
            self.assertNotEqual(
                runtime.discover_deployment_identity(config, SimpleNamespace(num_blocks=2025), "npu:0")["target"],
                identity["target"],
            )

    def test_profile_is_cached_then_online_reads_only_host_state(self):
        controller = budget.ContinuousTreeBudget()
        controller.configure_capacity(2025)
        caps = calibration.megatree_capabilities(48)
        previous_cal = load(
            "_continuous_profile_fixture", ROOT / "tests/ut/spec_decode/test_tree_budget_calibration.py"
        )
        # The profile's own tests exercise independent identity rejection; here
        # use its fixture to exercise the production lifecycle's cached lookup.
        identity = previous_cal.identity()
        band = calibration.LoadBand("small", 1, 4, 2048)
        measurements = [
            calibration.BudgetMeasurement("small", n, "frozen-same-request", wall, 160, 1, 1, True, 1, n, 48)
            for n, wall in ((15, 2.0), (32, 1.0))
        ]
        controller.profile, _ = calibration.calibrate_profile(identity, caps, (band,), measurements, fallback_budget=15)
        current = previous.batch({"long": 0}, prefill=True)
        current.seq_lens_np = [32]
        self_test = TestContinuousTreeBudget()
        self.assertEqual(self_test.publish(controller, current, {"long": 0}).budget, 15)
        decode = previous.batch({"long": 0})
        decode.seq_lens_np = [64]
        decode.amtb_waiting_prefills = 0
        with patch.object(runtime.subprocess, "run", side_effect=AssertionError("No online topology read")):
            self.assertEqual(self_test.publish(controller, decode, {"long": 0}, ("long",)).budget, 15)
            self.assertEqual(self_test.publish(controller, decode, {"long": 0}, ("long",)).budget, 32)


class TestContinuousReservations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mamba = stock.native_mamba_class()

    def test_capacity_wait_does_not_mutate_and_native_free_allows_join(self):
        # Two full-context 15-node bounds consume 2 * 176 pages plus NULL.
        kv, helper, requests = stock.fixture(self.mamba, pool_size=353, continuous=True)
        a, b, c = requests[:3]
        for request in (a, b):
            self.assertIsNotNone(helper.allocate_slots(request, 16))
            request.num_computed_tokens = request.num_prompt_tokens
            request.spec_token_ids = [-1] * 15
        calls, free = kv.calls, kv.block_pool.get_num_free_blocks()
        self.assertIsNone(helper.allocate_slots(c, 16))
        self.assertEqual((kv.calls, kv.block_pool.get_num_free_blocks()), (calls, free))
        self.assertIsNone(helper.receipt()["failed"])
        # A resident continues while the newcomer waits; no full-batch drain.
        self.assertIsNotNone(helper.allocate_slots(a, 16))
        kv.free(b)
        helper.on_request_finished(b.request_id)
        self.assertIsNotNone(helper.allocate_slots(c, 16))
        self.assertEqual(set(helper.receipt()["peak"]), {a.request_id, c.request_id})

    def test_growth_retains_peak_and_late_join_is_checked_against_live_bounds(self):
        kv, helper, requests = stock.fixture(self.mamba, pool_size=700, continuous=True)
        a, b, c = requests[:3]
        for request in (a, b):
            helper.allocate_slots(request, 16)
            request.num_computed_tokens = request.num_prompt_tokens
        a.spec_token_ids = [-1] * 32
        helper.allocate_slots(a, 33)
        a.spec_token_ids = [-1] * 15
        helper.allocate_slots(a, 16)
        self.assertEqual(helper.receipt()["peak"][a.request_id], 32)
        self.assertIsNotNone(helper.allocate_slots(c, 16))
        self.assertEqual(helper.receipt()["committed_bound"], 346 + 176 + 176)
        self.assertIsNone(helper.allocate_slots(requests[3], 16))
        for request in (a, b, c):
            kv.free(request)
            helper.on_request_finished(request.request_id)
        self.assertEqual(helper.receipt()["peak"], {})
        self.assertEqual(kv.block_pool.get_num_free_blocks(), 699)

    def test_pending_growth_is_reserved_before_new_prefill_and_consumption(self):
        kv, helper, requests = stock.fixture(self.mamba, pool_size=700, continuous=True)
        a, b, c = requests[:3]
        for request in (a, b):
            helper.allocate_slots(request, 16)
            request.num_computed_tokens = request.num_prompt_tokens
            request.spec_token_ids = [-1] * 32
        # Neither request has allocated its wide state yet. Already published
        # 32-node trees nevertheless consume the future admission commitment.
        helper.observe_publications((a, b))
        self.assertEqual(helper.receipt()["peak"], {a.request_id: 15, b.request_id: 15})
        self.assertEqual(helper.receipt()["committed_bound"], 692)
        calls, free = kv.calls, kv.block_pool.get_num_free_blocks()
        self.assertIsNone(helper.allocate_slots(c, 16))
        self.assertEqual((kv.calls, kv.block_pool.get_num_free_blocks()), (calls, free))
        self.assertIsNotNone(helper.allocate_slots(a, 33))
        self.assertIsNotNone(helper.allocate_slots(b, 33))
        self.assertEqual(helper.receipt()["peak"], {a.request_id: 32, b.request_id: 32})
        kv.free(b)
        helper.on_request_finished(b.request_id)
        self.assertIsNotNone(helper.allocate_slots(c, 16))

    def test_pending24_is_counted_and_downshift_does_not_release_peak(self):
        kv, helper, requests = stock.fixture(self.mamba, pool_size=533, continuous=True)
        a, b, newcomer = requests[:3]
        for request in (a, b):
            helper.allocate_slots(request, 16)
            request.num_computed_tokens = request.num_prompt_tokens
            request.spec_token_ids = [-1] * 24
        helper.observe_publications((a, b))
        self.assertEqual(helper.receipt()["committed_bound"], 532)
        calls, free = kv.calls, kv.block_pool.get_num_free_blocks()
        self.assertIsNone(helper.allocate_slots(newcomer, 16))
        self.assertEqual((kv.calls, kv.block_pool.get_num_free_blocks()), (calls, free))
        helper.allocate_slots(a, 25)
        a.spec_token_ids = [-1] * 15
        helper.allocate_slots(a, 16)
        self.assertEqual(helper.receipt()["peak"][a.request_id], 24)
        self.assertEqual(helper.receipt()["committed_bound"], 532)

    def test_nonzero_watermark_is_rejected_before_install_or_mutation(self):
        kv, original, requests = stock.fixture(self.mamba)
        kv.watermark_blocks = 1
        with (
            patch.object(stock.reservation, "_native_types", return_value=original._types),
            self.assertRaisesRegex(stock.reservation.ReservationError, "zero native watermark"),
        ):
            stock.reservation.AdaptiveTreeReservation(kv, continuous=True)
        self.assertEqual(kv.calls, 0)
        kv.watermark_blocks = 0
        with patch.object(stock.reservation, "_native_types", return_value=original._types):
            helper = stock.reservation.AdaptiveTreeReservation(kv, continuous=True)
        helper.allocate_slots(requests[0], 16)
        self.assertEqual(helper.receipt()["continuous_admissions"], 1)
        kv.free(requests[0])
        self.assertTrue(helper.on_request_finished(requests[0].request_id))
        self.assertEqual(helper.receipt()["last_stock"], {"B": 2025, "F": 2024, "P": 0})
        self.assertEqual(helper.receipt()["peak"], {})

    def test_unexpected_failure_after_native_mutation_remains_sticky(self):
        kv, helper, requests = stock.fixture(self.mamba, continuous=True)
        kv.mode = "partial_raise"
        with self.assertRaisesRegex(RuntimeError, "one native allocation"):
            helper.allocate_slots(requests[0], 16)
        with self.assertRaisesRegex(stock.reservation.ReservationError, "previously failed"):
            helper.allocate_slots(requests[1], 16)


if __name__ == "__main__":
    unittest.main()
