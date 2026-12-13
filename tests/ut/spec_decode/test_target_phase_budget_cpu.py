# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep actual Target per-request phase distinct from physical execution route."""

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[3]
COUNTERS = runpy.run_path(str(ROOT / "vllm_ascend/worker/v2/spec_decode/tree/runtime_status.py"))["TreeRuntimeCounters"]


def batch(phases, counts):
    value = NS(
        is_dummy=False,
        num_reqs=len(counts),
        num_reqs_after_padding=len(counts),
        has_prefill=any(phases) if phases is not None else False,
        num_tokens=sum(counts) + len(counts),
        num_tokens_after_padding=sum(counts) + len(counts),
        num_draft_tokens_per_req=counts,
    )
    if phases is not None:
        value.is_prefilling_np = phases
    return value


class TargetPhaseBudgetTests(unittest.TestCase):
    def test_mixed_target_forward_retains_both_logical_phases(self):
        counter = COUNTERS()
        counter.observe(batch([True, False], [0, 24]))
        values = counter.snapshot()
        self.assertEqual(values["target_forwards"], 1)
        self.assertEqual(values["target_budget_histogram"], {"2/0": 1, "2/24": 1})
        self.assertEqual(values["target_phase_budget_histogram"], {"prefill/2/0": 1, "decode/2/24": 1})

    def test_prefill_physical_decode_route_keeps_prefill_phase(self):
        counter = COUNTERS()
        value = batch([True], [0])
        value.decode_graph_eligible = True
        value.prefill_runs_as_decode_np = [True]
        counter.observe(value)
        self.assertEqual(counter.snapshot()["target_phase_budget_histogram"], {"prefill/1/0": 1})

    def test_dummy_observation_never_creates_consumption(self):
        counter = COUNTERS()
        before = counter.snapshot()
        counter.observe(NS(is_dummy=True))
        self.assertEqual(counter.snapshot(), before)

    def test_missing_phase_is_unknown_and_snapshot_cannot_modify_owner(self):
        counter = COUNTERS()
        counter.observe(batch(None, [24]))
        values = counter.snapshot()
        self.assertEqual(values["target_phase_budget_histogram"], {"unknown/1/24": 1})
        values["target_phase_budget_histogram"]["decode/1/24"] = 1
        self.assertNotIn("decode/1/24", counter.snapshot()["target_phase_budget_histogram"])


if __name__ == "__main__":
    unittest.main()
