# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend replay/accounting tests; no model imports or performance claims."""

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


class ReplayClock:
    def __init__(self):
        self.value = 0.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds

    def wait(self, engine, timeout):
        if engine.next_output_s > self.value + timeout:
            self.sleep(timeout)
            return False
        self.value = max(self.value, engine.next_output_s)
        return True


class TimedEngine(Engine):
    def __init__(self, clock):
        super().__init__()
        self.clock, self.next_output_s, self.emitted, self.inputs = clock, 1.0, {}, {}

    def add_request(self, request_id, prompt, params):
        self.emitted[request_id] = 0
        self.inputs[request_id] = prompt["prompt_token_ids"]
        return super().add_request(request_id, prompt, params)

    def step(self):
        outputs = super().step()
        self.next_output_s = self.clock.now() + 1.0
        for output in outputs:
            self.emitted[output.request_id] += 1
            output.outputs = [SimpleNamespace(token_ids=list(range(7, 7 + self.emitted[output.request_id])))]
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
        self.assertNotIn("injection_window", result)

    def window_service(self, rows, arrivals=None, slow_render=None):
        clock = ReplayClock()
        engine = TimedEngine(clock)
        llm = SimpleNamespace(llm_engine=engine, collective_rpc=lambda *a, **kw: [])
        rows = [dict(row, text=str(row["duration"])) for row in rows]

        def render(_tokenizer, row):
            if row["group"] == slow_render:
                clock.sleep(2.5)
            return [row["duration"]]

        def returned(output):
            return {
                "finished": output.finished,
                "input_token_ids": engine.inputs[output.request_id],
                "outputs": [
                    {
                        "output_token_ids": output.outputs[0].token_ids,
                        "text": "result",
                        "finish_reason": "stop",
                        "stop_reason": None,
                    }
                ],
            }

        def drain(_llm, **kwargs):
            self.assertFalse(engine.active)
            clock.sleep(0.2)
            return {"both_TP_drain": [{"rank": 0}, {"rank": 1}]}

        with (
            patch.multiple(common, render=render, returned_request=returned, counter_delta=lambda *a: []),
            patch.object(common, "retire", side_effect=drain) as retirement,
            patch.object(common, "oracle_module", return_value=SimpleNamespace(grade=lambda *a: {"passed": True})),
            patch.object(replay.time, "perf_counter", clock.now),
            patch.object(replay.time, "sleep", clock.sleep),
            patch.object(replay, "wait_for_output", clock.wait),
        ):
            service = replay.run_service(
                llm,
                None,
                lambda **kwargs: kwargs,
                rows,
                label="window",
                concurrency=2,
                arrivals=arrivals,
                injection_window=2.5,
            )
            replay.qualify_service(service, rows, {99}, {})
            summary = replay.summarize(service)
        self.assertEqual(1, retirement.call_count)
        self.assertEqual([0, 1], [r["rank"] for r in service["retirement"]["both_TP_drain"]])
        return engine, service, summary

    def test_injection_window_stops_closed_refill_and_drains_every_accepted_request(self):
        _, _, rows = self.service()
        rows.append({"group": "short4", "duration": 1, "sampling": {"max_tokens": 16}})
        engine, service, summary = self.window_service(rows)
        window = service["injection_window"]
        self.assertEqual(4, len(engine.joined))
        self.assertEqual(["short4"], service["not_submitted_groups"])
        self.assertEqual(["window/long", "window/short3"], window["client_outstanding_ids"])
        self.assertEqual(
            (4, 2, 4),
            (window["accepted_requests"], window["completed_requests"], window["chunk_visible_output_tokens"]),
        )
        self.assertTrue(all(r["enqueue_started_s"] < 2.5 for r in service["requests"]))
        self.assertAlmostEqual(6.2, window["accepted_set_complete_wall_s"])
        self.assertAlmostEqual(3.7, window["post_window_complete_drain_s"])
        self.assertEqual(4, summary["request_count"])
        self.assertAlmostEqual(4 / 2.5, summary["injection_window"]["chunk_visible_token_per_s"])
        self.assertFalse(service["client_outstanding_ids"])

    def test_open_window_keeps_external_arrivals_and_rendering_backlog(self):
        _, _, rows = self.service()
        rows.append({"group": "short4", "duration": 1, "sampling": {"max_tokens": 16}})
        arrivals = [0, 0.5, 2.0, 2.5, 4.0]
        engine, service, _ = self.window_service(rows, arrivals, slow_render="short1")
        window = service["injection_window"]
        self.assertEqual([0, 0.5, 2.0, 2.5, 4.0], arrivals)
        self.assertEqual(1, len(engine.joined))
        self.assertEqual(["short1", "short2"], window["due_not_injected_groups"])
        self.assertEqual(["short3", "short4"], window["future_arrival_groups"])
        self.assertEqual(["short1", "short2", "short3", "short4"], service["not_submitted_groups"])
        self.assertAlmostEqual(0.5, window["cutoff_observation_delay_s"])
        self.assertEqual((0, 0), (window["completed_requests"], window["chunk_visible_output_tokens"]))
        self.assertFalse(window["source_exhausted"])
        self.assertFalse(engine.active)

    def test_fixed_window_retains_idle_tail_after_source_exhaustion(self):
        rows = [{"group": "only", "duration": 1, "sampling": {"max_tokens": 16}}]
        _, service, _ = self.window_service(rows)
        window = service["injection_window"]
        self.assertTrue(window["source_exhausted"])
        self.assertEqual(1, window["completed_requests"])
        self.assertAlmostEqual(1.0, service["client_all_delivered_s"])
        self.assertAlmostEqual(2.7, service["complete_hot_wall_s"])
        self.assertAlmostEqual(0.2, window["post_window_complete_drain_s"])

    def test_no_arrival_before_window_keeps_whole_uninjected_population(self):
        rows = [{"group": "later", "duration": 1, "sampling": {"max_tokens": 16}}]
        engine, service, summary = self.window_service(rows, [3.0])
        self.assertFalse(engine.joined)
        self.assertEqual(["later"], service["not_submitted_groups"])
        self.assertEqual(0, summary["request_count"])
        self.assertEqual(["later"], service["injection_window"]["future_arrival_groups"])

    def test_invalid_injection_window_is_rejected_before_enqueue(self):
        engine, llm, rows = self.service()
        for duration in (0, -1, float("nan"), float("inf"), True, 600):
            with self.subTest(duration=duration), self.assertRaisesRegex(ValueError, "Injection window"):
                replay.run_service(llm, None, None, rows, label="invalid", concurrency=2, injection_window=duration)
        self.assertFalse(engine.joined)

    def test_engine_error_preserves_partial_and_waiting_requests(self):
        _, llm, rows = self.service(fail=True)
        sink = []
        with self.patches(), self.assertRaisesRegex(RuntimeError, "injected"):
            replay.run_service(llm, None, lambda **kwargs: kwargs, rows, label="test", concurrency=2, service_sink=sink)
        self.assertFalse(sink[0]["completed"])
        self.assertTrue(sink[0]["client_outstanding_ids"])
        self.assertEqual(["short3"], sink[0]["not_submitted_groups"])
        self.assertIn("complete_hot_wall_s", sink[0])

    def test_open_admission_timeout_preserves_accepted_and_uninjected_requests(self):
        for stall in ("add_request", "render"):
            with self.subTest(stall=stall):
                clock = ReplayClock()
                engine, llm, rows = self.service()
                add_request, rendered, sink = engine.add_request, [], []

                def render(_tokenizer, row, clock=clock, stall=stall, rendered=rendered):
                    rendered.append(row["group"])
                    if stall == "render" and row["group"] == "short1":
                        clock.sleep(1.1)
                    return [row["duration"]]

                def add(*args, clock=clock, stall=stall, add_request=add_request):
                    request_id = add_request(*args)
                    if stall == "add_request":
                        clock.sleep(1.1)
                    return request_id

                with (
                    self.patches(),
                    patch.object(common, "render", side_effect=render),
                    patch.object(common, "retire") as retirement,
                    patch.object(engine, "add_request", side_effect=add),
                    patch.object(replay.time, "perf_counter", clock.now),
                    self.assertRaisesRegex(ValueError, "Service timed out"),
                ):
                    replay.run_service(
                        llm,
                        None,
                        lambda **kwargs: kwargs,
                        rows,
                        label="timeout",
                        concurrency=2,
                        arrivals=[0] * len(rows),
                        timeout_s=1,
                        service_sink=sink,
                    )
                service = sink[0]
                self.assertEqual(["long"] if stall == "add_request" else ["long", "short1"], rendered)
                self.assertEqual(1, len(engine.joined))
                self.assertEqual(["long"], [r["group"] for r in service["requests"]])
                self.assertEqual("timeout/long", service["requests"][0]["internal_id"])
                self.assertEqual(["timeout/long"], service["client_outstanding_ids"])
                self.assertEqual(["short1", "short2", "short3"], service["not_submitted_groups"])
                self.assertEqual(1, service["submitted"])
                self.assertFalse(service["completed"])
                self.assertEqual({"timeout/long": 6}, engine.active)
                retirement.assert_not_called()
                self.assertAlmostEqual(1.1, service["complete_hot_wall_s"])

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

    def test_explicit_pool_limit_reaches_native_cache_configuration(self):
        self.assertEqual({}, replay.cache_options(SimpleNamespace(num_gpu_blocks=None)))
        self.assertEqual({"num_gpu_blocks_override": 2176}, replay.cache_options(SimpleNamespace(num_gpu_blocks=2176)))
        for value in (0, -1, True, 2176.0, "2176"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "state-pool limit"):
                replay.cache_options(SimpleNamespace(num_gpu_blocks=value))

    def test_calibrated_pool_reuses_already_loaded_configuration(self):
        profile = {"identity": {"resource_limits": {"num_blocks": 2198}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(profile))
            args = SimpleNamespace(
                amtb="ON",
                native_budget=48,
                hard_budget_cap=None,
                amtb_profile="continuous_v2",
                fixed_budget=None,
                calibration_profile=str(path),
                num_gpu_blocks=None,
                target_only=False,
            )
            with patch.object(common, "read", wraps=common.read) as read:
                config = replay.tree_configuration(args)
                self.assertEqual({"num_gpu_blocks_override": 2198}, replay.cache_options(args, config))
                args.num_gpu_blocks = 2176
                self.assertEqual({"num_gpu_blocks_override": 2176}, replay.cache_options(args, config))
                read.assert_called_once_with(str(path))

    def test_pool_profile_does_not_change_off_target_only_or_uncalibrated_starts(self):
        for mode, target_only, profile in (("OFF", False, "unused"), ("ON", True, "unused"), ("ON", False, None)):
            args = SimpleNamespace(
                amtb=mode,
                target_only=target_only,
                calibration_profile=profile,
                num_gpu_blocks=None,
            )
            with (
                self.subTest(mode=mode, target_only=target_only, profile=profile),
                patch.object(common, "read", side_effect=AssertionError("Profile must not be read")),
            ):
                self.assertEqual({}, replay.cache_options(args, {}))
                self.assertEqual({}, replay.cache_options(args))
                args.num_gpu_blocks = 2176
                self.assertEqual({"num_gpu_blocks_override": 2176}, replay.cache_options(args, {}))

    def test_invalid_profile_pool_is_rejected_without_rereading_disk(self):
        args = SimpleNamespace(
            amtb="ON",
            target_only=False,
            calibration_profile="already_loaded",
            num_gpu_blocks=None,
        )
        profiles = [{}, {"identity": {}}, {"identity": {"resource_limits": {}}}]
        profiles += [
            {"identity": {"resource_limits": {"num_blocks": value}}} for value in (None, 0, -1, True, 2198.0, "2198")
        ]
        for profile in profiles:
            with self.subTest(profile=profile), patch.object(common, "read") as read:
                with self.assertRaisesRegex(ValueError, "positive integer num_blocks"):
                    replay.cache_options(args, {"amtb_calibration_profile": profile})
                read.assert_not_called()
        with patch.object(common, "read") as read, self.assertRaisesRegex(ValueError, "positive integer num_blocks"):
            replay.cache_options(args, {})
        read.assert_not_called()

    def test_customer_cap_rejects_native_action_without_silently_changing_it(self):
        args = SimpleNamespace(
            amtb="OFF",
            native_budget=48,
            hard_budget_cap=24,
            amtb_profile="continuous_v2",
            fixed_budget=None,
            calibration_profile=None,
        )
        with self.assertRaisesRegex(ValueError, "Native OFF budget exceeds"):
            replay.tree_configuration(args)
        self.assertEqual(args.native_budget, 48)
        for budget, cap in ((48, None), (48, 48), (24, 24)):
            with self.subTest(budget=budget, cap=cap):
                args.native_budget, args.hard_budget_cap = budget, cap
                self.assertEqual(replay.tree_configuration(args)["budget"], budget)
        args.amtb, args.native_budget, args.hard_budget_cap = "ON", 48, 24
        config = replay.tree_configuration(args)
        self.assertEqual((config["budget"], config["amtb_max_budget"]), (48, 24))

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
            answer["output_token_ids"] = [7, 8, 99]
            record["window_visible_token_ids"] = [7, 8, 99]
            service.update(injection_window={"ended": True}, submitted=1, not_submitted_groups=[])
            replay.qualify_service(service, rows, {99}, reference)
            self.assertEqual(2, service["injection_window"]["chunk_visible_output_tokens"])
            record["window_visible_token_ids"] = [7, 9]
            with self.assertRaisesRegex(ValueError, "cumulative final-output prefix"):
                replay.qualify_service(service, rows, {99}, reference)


if __name__ == "__main__":
    unittest.main()
