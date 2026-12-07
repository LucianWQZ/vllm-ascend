# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Continuous lifecycle host invariants; model equivalence is tested separately."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


budget = load("_continuous_budget_cpu", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/adaptive_budget.py")
previous = load("_continuous_budget_fixture", ROOT / "tests/ut/spec_decode/test_adaptive_tree_budget.py")
stock = load("_continuous_reservation_fixture", ROOT / "tests/ut/core/test_amtb_reservation.py")


class TestContinuousTreeBudget(unittest.TestCase):
    def publish(self, controller, current, residents, cached=()):
        decision = controller.begin(current, residents, set(), set(cached))
        controller.mark_built(current.num_reqs, 48)
        controller.complete()
        controller.publish(current, residents, skipped=False)
        return decision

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

    def test_unexpected_failure_after_native_mutation_remains_sticky(self):
        kv, helper, requests = stock.fixture(self.mamba, continuous=True)
        kv.mode = "partial_raise"
        with self.assertRaisesRegex(RuntimeError, "one native allocation"):
            helper.allocate_slots(requests[0], 16)
        with self.assertRaisesRegex(stock.reservation.ReservationError, "previously failed"):
            helper.allocate_slots(requests[1], 16)


if __name__ == "__main__":
    unittest.main()
