# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend replay tests; no model imports and no throughput assertions."""

import importlib.util
import json
import queue
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BENCHMARK = Path(__file__).resolve().parents[3] / "benchmarks/amtb"
COMMON_SPEC = importlib.util.spec_from_file_location("run_columnmap", BENCHMARK / "run_columnmap.py")
common = importlib.util.module_from_spec(COMMON_SPEC)
sys.modules[COMMON_SPEC.name] = common
COMMON_SPEC.loader.exec_module(common)
SPEC = importlib.util.spec_from_file_location("_continuous_replay_cpu", BENCHMARK / "run_continuous.py")
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class Engine:
    def __init__(self, fail=False):
        self.active, self.joined, self.tick, self.fail = {}, [], 0, fail
        self.engine_core = SimpleNamespace(outputs_queue=queue.Queue())
        self.engine_core.outputs_queue.put("ready")

    def has_unfinished_requests(self):
        return bool(self.active)

    def add_request(self, request_id, prompt, params):
        self.joined.append((request_id, set(self.active)))
        self.active[request_id] = prompt["prompt_token_ids"][0]
        return request_id

    def step(self):
        self.tick += 1
        if self.fail and self.tick == 2:
            raise RuntimeError("injected engine failure")
        outputs = []
        for request_id in list(self.active):
            self.active[request_id] -= 1
            done = self.active[request_id] == 0
            outputs.append(SimpleNamespace(request_id=request_id, finished=done, outputs=[object()]))
            if done:
                del self.active[request_id]
        return outputs


class ContinuousReplayTests(unittest.TestCase):
    def service(self, fail=False):
        engine = Engine(fail)
        llm = SimpleNamespace(llm_engine=engine, collective_rpc=lambda *a, **kw: [])
        rows = [
            {"group": g, "duration": d, "sampling": {"max_tokens": 16}}
            for g, d in (("long", 6), ("short1", 1), ("short2", 1), ("short3", 1))
        ]
        return engine, llm, rows

    def patches(self):
        return patch.multiple(
            common,
            render=lambda tokenizer, row: [row["duration"]],
            returned_request=lambda output: {"request_id": output.request_id},
            retire=lambda llm, **kwargs: {"both_TP_drain": []},
            counter_delta=lambda before, after: [],
        )

    def test_replacement_executes_while_old_request_is_live(self):
        engine, llm, rows = self.service()
        with self.patches(), patch.object(common, "retire", return_value={"both_TP_drain": []}) as retire:
            result = replay.run_service(llm, None, lambda **kwargs: kwargs, rows, label="test", concurrency=2)
        self.assertTrue(result["completed"])
        self.assertEqual(4, len(result["requests"]))
        self.assertIn("test/long", engine.joined[2][1])
        self.assertIn("test/long", engine.joined[3][1])
        self.assertEqual(1, retire.call_count)  # No cohort drain before replacement.
        self.assertFalse(result["client_outstanding_ids"])

    def test_engine_error_preserves_partial_and_waiting_requests(self):
        _, llm, rows = self.service(fail=True)
        sink = []
        with self.patches(), self.assertRaisesRegex(RuntimeError, "injected"):
            replay.run_service(llm, None, lambda **kwargs: kwargs, rows, label="test", concurrency=2, service_sink=sink)
        self.assertFalse(sink[0]["completed"])
        self.assertTrue(sink[0]["client_outstanding_ids"])
        self.assertEqual(["short3"], sink[0]["not_submitted_groups"])
        self.assertIn("complete_hot_wall_s", sink[0])

    def test_open_arrival_identity_order_and_finiteness(self):
        rows = [{"group": "a"}, {"group": "b"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arrivals.json"
            path.write_text(json.dumps([{"group": "a", "at_s": 0}, {"group": "b", "at_s": 0.25}]))
            self.assertEqual([0, 0.25], replay.arrival_times(path, rows))
            for times in ((1, 0), (0, float("nan")), (0, float("inf")), (0, -1)):
                path.write_text(json.dumps([{"group": "a", "at_s": times[0]}, {"group": "b", "at_s": times[1]}]))
                with self.assertRaises(ValueError):
                    replay.arrival_times(path, rows)
            path.write_text(json.dumps([{"group": "b", "at_s": 0}, {"group": "a", "at_s": 1}]))
            with self.assertRaisesRegex(ValueError, "order"):
                replay.arrival_times(path, rows)

    def test_stalled_frontend_wait_obeys_deadline_and_keeps_pending_work(self):
        engine, llm, rows = self.service()
        engine.engine_core.outputs_queue.get_nowait()
        sink = []
        with self.patches(), self.assertRaisesRegex(ValueError, "timed out"):
            replay.run_service(
                llm,
                None,
                lambda **kwargs: kwargs,
                rows,
                label="stalled",
                concurrency=2,
                timeout_s=0.01,
                service_sink=sink,
            )
        self.assertEqual(0, engine.tick)
        self.assertEqual(2, sink[0]["submitted"])
        self.assertEqual(2, len(sink[0]["client_outstanding_ids"]))
        self.assertFalse(sink[0]["completed"])

    def test_auxiliary_target_only_cannot_keep_tree_configuration(self):
        args = SimpleNamespace(
            target_only=True, amtb="OFF", fixed_budget=None, calibration_profile=None, hard_budget_cap=None
        )
        self.assertEqual(
            {"speculative_config": None, "additional_config": {}}, replay.decoding_options(args, {"budget": 48})
        )
        args.amtb = "ON"
        with self.assertRaisesRegex(ValueError, "cannot enable tree"):
            replay.decoding_options(args, {})

    def test_load_plan_uses_relative_paths_and_real_concurrency_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "requests.json").write_text("[]")
            plan = path / "plan.json"
            plan.write_text(json.dumps([{"label": "low", "requests": "requests.json", "concurrency": 2}]))
            args = SimpleNamespace(load_plan=str(plan), requests=None, arrivals=None, max_num_seqs=4)
            with patch.object(replay, "load_requests", return_value=[{"group": "a"}]):
                result = replay.load_plan(args)
            self.assertEqual(str(path / "requests.json"), result[0]["request_file"])
            self.assertEqual(2, result[0]["concurrency"])
            args.max_num_seqs = 1
            with self.assertRaisesRegex(ValueError, "concurrency"):
                replay.load_plan(args)

    def test_terminal_is_excluded_and_repeated_input_requires_full_ids(self):
        rows = [{"group": "a", "text": "input", "sampling": {"max_tokens": 8}}]
        answer = {"output_token_ids": [7, 8, 99], "text": "answer", "finish_reason": "stop", "stop_reason": None}
        record = {
            "group": "a",
            "rendered_input_ids": [1, 2],
            "output": {"finished": True, "input_token_ids": [1, 2], "outputs": [answer]},
        }
        service = {"completed": True, "requests": [record]}
        oracle = SimpleNamespace(grade=lambda *args: {"passed": True})
        reference = {}
        with patch.object(common, "oracle_module", return_value=oracle):
            replay.qualify_service(service, rows, {99}, reference)
            self.assertEqual(2, record["output_tokens_before_terminal"])
            answer["output_token_ids"] = [7, 99, 8]
            with self.assertRaisesRegex(ValueError, "beyond EOS"):
                replay.qualify_service(service, rows, {99}, reference)
            answer["output_token_ids"] = [7, 9, 99]
            with self.assertRaisesRegex(ValueError, "greedy output differs"):
                replay.qualify_service(service, rows, {99}, reference)


if __name__ == "__main__":
    unittest.main()
