# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend replay tests; no model imports and no throughput assertions."""

import importlib.util
import json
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
        rows = [{"group": g, "duration": d, "sampling": {"max_tokens": 16}}
                for g, d in (("long", 6), ("short1", 1), ("short2", 1), ("short3", 1))]
        return engine, llm, rows

    def patches(self):
        return patch.multiple(
            common,
            render=lambda tokenizer, row: [row["duration"]],
            returned_request=lambda output: {"request_id": output.request_id},
            retire=lambda llm: {"both_TP_drain": []},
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
            replay.run_service(llm, None, lambda **kwargs: kwargs, rows, label="test", concurrency=2,
                               service_sink=sink)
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


if __name__ == "__main__":
    unittest.main()
