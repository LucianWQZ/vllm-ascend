# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic host evidence exercises the reader, not hardware performance."""

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[3]
_FILE = _ROOT / "benchmarks/amtb/compare_continuous.py"
_SPEC = importlib.util.spec_from_file_location("_compare_continuous_cpu", _FILE)
C = importlib.util.module_from_spec(_SPEC)
with patch.object(sys, "path", [str(_FILE.parent), *sys.path]):
    _SPEC.loader.exec_module(C)


def fixture(directory, adaptive, suffix=""):
    oracle, capacity, budget = C.common.oracle_module(), 48 if adaptive else 24, 15 if adaptive else 24
    prompt = oracle.PREFIX + "000000000001,Oslo,Basic,Create\n000000000002,Rome,Pro,Renew"
    rows = [dict(group="task", text=prompt, seed=7, sampling=dict(temperature=0, max_tokens=64))]
    requests = directory / "requests.json"
    requests.write_text(json.dumps(rows))
    identity = dict(
        target="synthetic",
        resource_limits=dict(
            max_model_len=2048, max_num_seqs=2, max_tree_budget=24, num_blocks=300 if adaptive else 200
        ),
    )
    counters = dict(
        target_forwards=2,
        prefill_forwards=1,
        logical_query_rows=2 + budget + 1,
        physical_query_rows=2 + budget + 1,
        target_request_rows=2,
        physical_request_rows=2,
        target_r_histogram={"1": 2},
    )
    after = dict(
        calibration_identity=identity,
        physical_capacity=capacity,
        native_state_slots=capacity + 1,
        counters=counters,
        proposal_r_budget_histogram={"1/15": 2} if adaptive else {},
        prefill_proposal_r_budget_histogram={"1/15": 1} if adaptive else {},
        decode_proposal_r_budget_histogram={"1/15": 1} if adaptive else {},
        continuous_lifecycle=dict(target_budget_histogram={"1/0": 1, "1/15": 1}) if adaptive else None,
        failed=False,
        counts={},
        native_idle_before_synchronize=True,
        native_idle_after_synchronize=True,
        synchronize_calls=1,
    )
    before = copy.deepcopy(after)
    before["counters"] = {k: {} if isinstance(v, dict) else 0 for k, v in counters.items()}
    for key in (
        "proposal_r_budget_histogram",
        "prefill_proposal_r_budget_histogram",
        "decode_proposal_r_budget_histogram",
    ):
        before[key] = {}
    if adaptive:
        before["continuous_lifecycle"]["target_budget_histogram"] = {}
    before, after = [[dict(copy.deepcopy(s), rank=r) for r in (0, 1)] for s in (before, after)]
    scale = 0.5 if adaptive else 1.0
    record = dict(
        group="task",
        external_id="measure_0/default/task",
        rendered_input_ids=[7, 8],
        scheduled_arrival_s=0,
        enqueue_s=0.1 * scale,
        first_chunk_s=0.8 * scale,
        finished_s=0.9 * scale,
        latency_s=0.8 * scale,
        arrival_latency_s=0.9 * scale,
        ingress_delay_s=0.1 * scale,
        client_live_at_enqueue=[],
        output=dict(
            finished=True,
            input_token_ids=[7, 8],
            outputs=[
                dict(
                    output_token_ids=[42, 151645],
                    text=oracle.expected_csv(prompt),
                    finish_reason="stop",
                    stop_reason=None,
                )
            ],
        ),
    )
    service = dict(
        label="measure_0/default",
        band="default",
        repeat=0,
        mode="closed",
        completed=True,
        submitted=1,
        not_submitted_groups=[],
        client_outstanding_ids=[],
        requests=[record],
        complete_hot_wall_s=scale,
        client_all_delivered_s=0.95 * scale,
        runtime_before_by_TP=before,
        retirement=dict(wall_s=0.04 * scale, both_TP_drain=after),
        counter_deltas_by_TP=C.common.counter_delta(before, after),
        request_file_sha256=C.common.digest(requests),
    )
    warm = copy.deepcopy(service)
    warm["label"], warm["requests"][0]["external_id"] = "warm", "warm/task"
    raw = dict(
        schema="continuous-tree-raw-v2",
        execution_mode="tree",
        cold_load_and_ready_s=3 + len(suffix),
        args=dict(
            amtb="ON" if adaptive else "OFF",
            native_budget=capacity,
            hard_budget_cap=24 if adaptive else None,
            max_num_seqs=2,
            context=2048,
            repeats=1,
            warmup_requests=1,
            amtb_profile="continuous_v2",
        ),
        loaded_worker_identity=after,
        loaded_source_identity=dict(files=[dict(sha256="synthetic")]),
        eos_identity=dict(effective_ids=[151645]),
        warmup_services=[warm],
        services=[service],
        load_plan=[
            dict(
                label="default",
                concurrency=2,
                request_file=str(requests),
                request_file_sha256=C.common.digest(requests),
                arrivals=None,
                arrival_file=None,
                arrival_file_sha256=None,
            )
        ],
    )
    path = directory / f"{'on' if adaptive else 'off'}{suffix}.json"
    path.write_text(json.dumps(raw))
    return path, raw


def add_window(raw, duration=0.4):
    raw["args"]["injection_window"] = duration
    service = raw["services"][0]
    records = service["requests"]
    for record in records:
        record["enqueue_started_s"] = record["enqueue_s"] - 0.01
        record["window_visible_token_ids"] = (
            record["output"]["outputs"][0]["output_token_ids"] if record["finished_s"] < duration else []
        )
    service["injection_window"] = dict(
        duration_s=duration,
        ended=True,
        cutoff_observed_s=duration,
        cutoff_observation_delay_s=0,
        accepted_requests=len(records),
        completed_requests=sum(r["finished_s"] < duration for r in records),
        client_outstanding_ids=sorted(r["external_id"] for r in records if r["finished_s"] >= duration),
        not_injected_groups=[],
        due_not_injected_groups=[],
        future_arrival_groups=[],
        source_exhausted=True,
        chunk_visible_returned_token_ids_including_terminal=sum(len(r["window_visible_token_ids"]) for r in records),
        accepted_set_complete_wall_s=service["complete_hot_wall_s"],
        post_window_complete_drain_s=service["complete_hot_wall_s"] - duration,
    )


class TestCompareContinuous(unittest.TestCase):
    def test_public_open_arrival_annotations_preserve_schedule_validation(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            paths = [fixture(root, adaptive) for adaptive in (False, True)]
            arrivals = root / "arrivals.json"
            arrivals.write_text(json.dumps([dict(group="task", at_s=0, phase="recovery")]))
            for path, raw in paths:
                raw["load_plan"][0].update(
                    arrivals=[0], arrival_file=str(arrivals), arrival_file_sha256=C.common.digest(arrivals)
                )
                raw["services"][0]["mode"] = "open"
                path.write_text(json.dumps(raw))
            report = C.compare([paths[0][0]], [paths[1][0]])
            self.assertIsNone(report["primary_totals"])
            self.assertFalse(report["pairs"][0]["primary_eligible"])
            self.assertEqual(report["pairs"][0]["effect"]["hot_wall_reduction_fraction"], 0.5)
            self.assertFalse(report["bands"]["default"]["primary_eligible"])
            paths[1][1]["load_plan"][0]["arrivals"] = [0.1]
            paths[1][0].write_text(json.dumps(paths[1][1]))
            with self.assertRaisesRegex(ValueError, "arrival program changed"):
                C.compare([paths[0][0]], [paths[1][0]])

    def test_mixed_arrivals_keep_open_elapsed_cost_out_of_primary_totals(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            paths = [fixture(root, adaptive) for adaptive in (False, True)]
            arrivals = root / "arrivals.json"
            arrivals.write_text(json.dumps([dict(group="task", at_s=0)]))
            for path, raw in paths:
                plan = copy.deepcopy(raw["load_plan"][0])
                plan.update(
                    label="open",
                    arrivals=[0],
                    arrival_file=str(arrivals),
                    arrival_file_sha256=C.common.digest(arrivals),
                )
                raw["load_plan"].append(plan)
                service = copy.deepcopy(raw["services"][0])
                service.update(label="measure_0/open", band="open", mode="open")
                service["requests"][0]["external_id"] = "measure_0/open/task"
                service["complete_hot_wall_s"] *= 5
                raw["services"].append(service)
                path.write_text(json.dumps(raw))
            report = C.compare([paths[0][0]], [paths[1][0]])
            self.assertEqual(report["primary_totals"]["reference"]["complete_hot_wall_s"], 1)
            self.assertEqual(report["primary_totals"]["candidate"]["complete_hot_wall_s"], 0.5)
            self.assertEqual(report["bands"]["open"]["reference"]["complete_hot_wall_s"], 5)
            self.assertFalse(report["bands"]["open"]["primary_eligible"])
            self.assertTrue(report["bands"]["default"]["primary_eligible"])

    def test_equal_work_recomputes_totals_and_does_not_expand_n(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            refs, candidates = [], []
            for suffix in ("", "repeat"):
                refs.append(fixture(root, False, suffix)[0])
                candidates.append(fixture(root, True, suffix)[0])
            original = [p.read_bytes() for p in refs + candidates]
            report = C.compare(refs, candidates)
            self.assertEqual(report["primary_totals"]["effect"]["hot_wall_reduction_fraction"], 0.5)
            self.assertEqual(report["bands"]["default"]["n_distinct_populations"], 1)
            self.assertEqual(report["bands"]["default"]["paired_services"], 2)
            self.assertIsNone(report["independent_n"])
            self.assertEqual([p.read_bytes() for p in refs + candidates], original)

    def test_rejects_changed_ids_resources_clocks_and_tp(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            reference, _ = fixture(root, False)
            candidate, original = fixture(root, True)
            for mutation in ("ids", "memory", "pool", "pool_controls", "clock", "tp", "hash", "context"):
                raw = copy.deepcopy(original)
                if mutation == "ids":
                    raw["services"][0]["requests"][0]["output"]["outputs"][0]["output_token_ids"][0] = 43
                elif mutation == "memory":
                    raw["args"]["gpu_memory_utilization"] = 0.9
                elif mutation in ("pool", "pool_controls"):
                    raw["args"]["num_gpu_blocks"] = (
                        1
                        if mutation == "pool"
                        else raw["loaded_worker_identity"][0]["calibration_identity"]["resource_limits"]["num_blocks"]
                    )
                elif mutation == "clock":
                    raw["services"][0]["client_all_delivered_s"] = 99
                elif mutation == "tp":
                    raw["services"][0]["counter_deltas_by_TP"][1]["delta"]["target_forwards"] += 1
                elif mutation == "hash":
                    raw["load_plan"][0]["request_file_sha256"] = "changed"
                else:
                    raw["loaded_worker_identity"][0]["calibration_identity"]["resource_limits"]["max_model_len"] = 1024
                candidate.write_text(json.dumps(raw))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    C.compare([reference], [candidate])

    def test_window_rejects_changed_cutoff_injection_backlog_and_drain(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            paths = [fixture(root, adaptive) for adaptive in (False, True)]
            for path, raw in paths:
                add_window(raw)
                path.write_text(json.dumps(raw))
            C.compare([paths[0][0]], [paths[1][0]])
            original = copy.deepcopy(paths[1][1])
            for mutation in ("duration", "enqueue", "outstanding", "future", "drain", "missing"):
                raw = copy.deepcopy(original)
                window = raw["services"][0]["injection_window"]
                if mutation == "duration":
                    window["duration_s"] = 0.3
                elif mutation == "enqueue":
                    raw["services"][0]["requests"][0]["enqueue_started_s"] = 0.4
                elif mutation == "outstanding":
                    window["client_outstanding_ids"] = []
                elif mutation == "future":
                    window["future_arrival_groups"] = ["task"]
                elif mutation == "drain":
                    window["post_window_complete_drain_s"] = 9
                else:
                    del window["accepted_requests"]
                paths[1][0].write_text(json.dumps(raw))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    C.compare([paths[0][0]], [paths[1][0]])

    def test_empty_open_window_preserves_future_work_and_zero_latency_population(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            paths = [fixture(root, adaptive) for adaptive in (False, True)]
            arrivals = root / "arrivals.json"
            arrivals.write_text(json.dumps([dict(group="task", at_s=1.5)]))
            for path, raw in paths:
                raw["load_plan"][0].update(
                    arrivals=[1.5], arrival_file=str(arrivals), arrival_file_sha256=C.common.digest(arrivals)
                )
                service = raw["services"][0]
                service.update(
                    mode="open",
                    requests=[],
                    submitted=0,
                    not_submitted_groups=["task"],
                    complete_hot_wall_s=1.2,
                    client_all_delivered_s=0,
                )
                after = copy.deepcopy(service["runtime_before_by_TP"])
                service["retirement"] = dict(wall_s=0.2, both_TP_drain=after)
                service["counter_deltas_by_TP"] = C.common.counter_delta(service["runtime_before_by_TP"], after)
                add_window(raw, 1.0)
                service["injection_window"].update(
                    not_injected_groups=["task"], future_arrival_groups=["task"], source_exhausted=False
                )
                path.write_text(json.dumps(raw))
            report = C.compare([paths[0][0]], [paths[1][0]])
            self.assertIsNone(report["primary_totals"])
            pair = report["pairs"][0]
            self.assertIsNone(pair["effect"])
            self.assertEqual(pair["reference"]["request_count"], 0)
            self.assertEqual(pair["reference"]["client_latency"]["latency_s"]["n"], 0)
            self.assertIsNone(pair["reference"]["client_latency"]["latency_s"]["maximum"])
            self.assertEqual(pair["reference"]["injection_window"]["future_arrival_groups"], ["task"])

    def test_window_services_are_descriptive_and_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory(dir=_ROOT) as directory:
            root = Path(directory)
            paths = [fixture(root, adaptive) for adaptive in (False, True)]
            for path, raw in paths:
                add_window(raw)
                path.write_text(json.dumps(raw))
            report = C.compare([paths[0][0]], [paths[1][0]])
            self.assertIsNone(report["primary_totals"])
            self.assertIsNone(report["pairs"][0]["effect"])
            output = root / "summary.json"
            output.write_text("preserve")
            with self.assertRaises(ValueError):
                C.main(["--reference", str(paths[0][0]), "--candidate", str(paths[1][0]), "--output", str(output)])
            self.assertEqual(output.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()


def test_reclaim_identity_requires_explicit_actual_worker_policy():
    identity = dict(resource_limits=dict(live_reclaim_enabled=True))
    raw = dict(
        args=dict(amtb="ON", fixed_budget=None, calibration_profile="frozen-profile.json"),
        loaded_worker_identity=[
            dict(
                live_reclaim_enabled=True,
                live_reclaim_control_mode="auto",
                continuous_lifecycle=dict(fixed_budget=None),
            )
        ],
    )
    assert C.reclaim_policy(raw, identity) == dict(enabled=True, control_mode="auto")
    for key in ("live_reclaim_enabled", "live_reclaim_control_mode"):
        invalid = copy.deepcopy(raw)
        del invalid["loaded_worker_identity"][0][key]
        try:
            C.reclaim_policy(invalid, identity)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing worker policy field accepted")
    identity["resource_limits"]["live_reclaim_enabled"] = 0
    try:
        C.reclaim_policy(raw, identity)
    except ValueError:
        pass
    else:
        raise AssertionError("Non-bool identity accepted")
