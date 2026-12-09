# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU call-chain tests, using actual native control and retirement ASTs.

The allocation fixture runs the real core/Ascend Mamba formulas. Model compute,
transport, and the rest of the native scheduling loop are deliberately outside
this test. A discoverable vLLM source dependency is required, never skipped.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import pickle
import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


stock = load("_tree_reservation_fixture", Path(__file__).with_name("test_amtb_reservation.py"))
prefill = load("_tree_prefill_cpu", ROOT / "vllm_ascend/core/tree_prefill.py")


def native_sources():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("A vLLM source package is required for scheduler call-chain tests")
    root = Path(next(iter(spec.submodule_search_locations)))
    scheduler_path = root / "v1/core/sched/scheduler.py"
    tree = ast.parse(scheduler_path.read_text())
    scheduler = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    methods = {n.name: n for n in scheduler.body if isinstance(n, ast.FunctionDef)}
    queue_path = root / "v1/core/sched/request_queue.py"
    queue_tree = ast.parse(queue_path.read_text())
    queue = next(n for n in queue_tree.body if isinstance(n, ast.ClassDef) and n.name == "FCFSRequestQueue")
    return scheduler_path, methods, queue_path, queue


def compile_module(nodes, filename, namespace):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(filename), "exec"),
        namespace,
    )


def harness():
    path, methods, queue_path, queue = native_sources()
    controls = methods["schedule"]
    assignments = [
        n
        for n in ast.walk(controls)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "req_index" for t in n.targets)
        and "_tree_single_prefill" in ast.unparse(n)
    ]
    admission = [n for n in ast.walk(controls) if isinstance(n, ast.If) and "_tree_decode_only" in ast.unparse(n.test)]
    if len(assignments) != 1 or len(admission) != 1:
        raise RuntimeError("Native vLLM lacks the two common single-prefill controls")
    queue_namespace = {
        "__name__": "vllm.v1.core.sched.request_queue",
        "deque": deque,
        "Request": stock.Request,
        "RequestQueue": object,
    }
    compile_module([copy.deepcopy(queue)], queue_path, queue_namespace)
    # The two native host control nodes are inserted unchanged into a small
    # allocation driver. Native freeing below executes its complete real body.
    base = ast.parse("""
class Scheduler:
    def __init__(self, context):
        self.__dict__.update(context)
    def schedule(self, throttle_prefills=False):
        self.native_calls, self.native_spec_tokens = self.native_calls + 1, self.num_spec_tokens
        if self.raise_native:
            raise RuntimeError("native schedule failed")
        scheduled_new_reqs = []
        num_scheduled_tokens = {}
        CONTROL_RUNNING
        self.native_running_index = req_index
        while self.waiting and self._pause_state.name == "UNPAUSED" and not self.zero_native:
            CONTROL_WAITING
            request = self.waiting.pop_request()
            if self.allocate:
                self.kv_cache_manager.allocate_slots(request, request.num_tokens,
                    new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks)
            self.running.append(request)
            request.num_computed_tokens = request.num_tokens
            num_scheduled_tokens[request.request_id] = request.num_tokens
            scheduled_new_reqs.append(request)
        return NS(total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
                  num_scheduled_tokens=num_scheduled_tokens, scheduled_new_reqs=scheduled_new_reqs)
""").body[0]
    schedule = base.body[1]
    schedule.body[4] = copy.deepcopy(assignments[0])
    schedule.body[6].body[0] = copy.deepcopy(admission[0])
    free_names = ("_free_request", "_free_blocks", "_free_request_blocks", "_request_blocks_can_be_freed")
    base.body.extend(copy.deepcopy(methods[name]) for name in free_names)
    namespace = {"__name__": "vllm.v1.core.sched.scheduler", "NS": NS}
    compile_module([base], path, namespace)
    source_path = ROOT / "vllm_ascend/core/tree_scheduler.py"
    source = ast.parse(source_path.read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "TreeScheduler")
    namespace.update(
        {
            "__name__": "_actual_tree_scheduler_cpu",
            "TreeShape": NS(
                from_config=lambda c: NS(draft_node_budget=c.tree.budget, target_verification_width=c.tree.budget + 1)
            ),
            "MambaSpec": stock.MambaSpec,
            "cdiv": lambda a, b: (a + b - 1) // b,
            "get_tree_spec_config": lambda c: c.tree,
            "PROFILE": prefill.PROFILE,
            "require": prefill.require,
            "validate_native_controls": prefill.validate_native_controls,
            "validate_scope": prefill.validate_scope,
            "execute_once": prefill.execute_once,
            "logger": Mock(),
        }
    )
    compile_module([copy.deepcopy(cls)], source_path, namespace)
    return namespace, queue_namespace["FCFSRequestQueue"]


class TestTreeFiniteProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mamba = stock.native_mamba_class()

    def make(self, *, mode="ON", profile=prefill.PROFILE, budget=48, count=8):
        namespace, queue = harness()
        kv, helper, requests = stock.fixture(self.mamba, continuous=profile == "continuous_v2")
        requests = requests[:count]
        for request in requests:
            request.sampling_params = NS(max_tokens=64, n=1, temperature=0.0, sampling_type=NS(name="GREEDY"))
            request.num_tokens = request.num_prompt_tokens
            request.has_encoder_inputs = request.resumable = request.use_structured_output = False
            request.num_output_placeholders = 0
            request.is_prefill_chunk = False
            request.status = NS(name="WAITING")
            request.finished = False
            request.is_finished = lambda request=request: request.finished
        c = NS(async_scheduling=False, enable_chunked_prefill=False, max_num_batched_tokens=2048)
        config = NS(
            scheduler_config=c,
            parallel_config=NS(pipeline_parallel_size=1),
            model_config=NS(enforce_eager=True),
            cache_config=NS(enable_prefix_caching=False),
            speculative_config=NS(max_num_new_slots_for_drafting=15),
            tree=NS(amtb=mode, amtb_profile=profile, budget=budget),
        )
        context = dict(
            vllm_config=config,
            scheduler_config=c,
            kv_cache_manager=kv,
            num_lookahead_tokens=15,
            num_spec_tokens=15,
            dynamic_sd_lookup=None,
            policy=NS(name="FCFS"),
            cache_aware_window=0,
            waiting=queue(requests),
            running=[],
            connector=None,
            ec_connector=None,
            aux_output_connector=None,
            lora_config=None,
            is_encoder_decoder=False,
            is_mm_encoder_only=False,
            num_waiting_for_streaming_input=0,
            kv_holding_waiting=[],
            async_kv_waiting=[],
            deferred_waiting=[],
            max_num_active_reqs=8,
            max_num_running_reqs=8,
            _pause_state=NS(name="UNPAUSED"),
            max_num_scheduled_tokens=2048,
            native_calls=0,
            raise_native=False,
            zero_native=False,
            allocate=mode == "ON",
            _inflight_prefills=set(),
            _unreserve_parked=lambda r: None,
            _set_kv_fetch_stage=lambda r, stage: None,
            _connector_finished=lambda r: (False, None),
            encoder_cache_manager=NS(free=Mock()),
            _pending_encoder_input_ids={},
            finished_req_ids=set(),
            finished_req_ids_dict=None,
            requests={r.request_id: r for r in requests},
            defer_block_free=False,
        )
        namespace["AdaptiveTreeReservation"] = lambda manager, **options: helper
        scheduler = namespace["TreeScheduler"](context)
        return scheduler, helper, requests, namespace

    def test_continuous_waiting_snapshot_is_post_schedule_and_common_to_off_on(self):
        for mode in ("OFF", "ON"):
            with self.subTest(mode=mode):
                scheduler, _, _, _ = self.make(mode=mode, profile="continuous_v2")
                result = scheduler.schedule()
                self.assertEqual(result.amtb_waiting_prefills, 7)
                scheduler.waiting.pop_request()
                self.assertEqual((result.amtb_waiting_prefills, len(scheduler.waiting)), (7, 6))
        scheduler, _, _, _ = self.make(mode="OFF")
        self.assertFalse(hasattr(scheduler.schedule(), "amtb_waiting_prefills"))

    def test_waiting_survives_scheduler_pickle_and_actual_batch_constructor_keyword(self):
        output_path = native_sources()[0].with_name("output.py")
        output = next(
            node
            for node in ast.parse(output_path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "SchedulerOutput"
        )
        globals().update(dataclass=dataclasses.dataclass, field=dataclasses.field)
        compile_module([copy.deepcopy(output)], output_path, globals())
        packet = globals()["SchedulerOutput"]([], NS(), {}, 0, {}, {}, set(), [])
        packet.amtb_waiting_prefills = 3
        received = pickle.loads(pickle.dumps(("execute_model", (packet,), {}, 0), protocol=pickle.HIGHEST_PROTOCOL))[1][
            0
        ]
        runner_path = ROOT / "vllm_ascend/worker/v2/model_runner.py"
        constructor = next(
            node
            for node in ast.walk(ast.parse(runner_path.read_text()))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "AscendInputBatch"
        )
        keyword = next((item for item in constructor.keywords if item.arg == "amtb_waiting_prefills"), None)
        self.assertIsNotNone(keyword, "Runner must explicitly transfer the scheduler snapshot")
        batch_path = ROOT / "vllm_ascend/worker/v2/input_batch.py"
        batch = next(
            node
            for node in ast.parse(batch_path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "AscendInputBatch"
        )
        # Host-only base: execute the real plugin dataclass and transfer keyword,
        # without allocating any of its unrelated device input buffers.
        namespace = dict(
            __name__=__name__, dataclass=dataclasses.dataclass, InputBatch=object, scheduler_output=received
        )
        compile_module([copy.deepcopy(batch)], batch_path, namespace)
        expression = ast.Expression(
            ast.Call(func=ast.Name(id="AscendInputBatch", ctx=ast.Load()), args=[], keywords=[copy.deepcopy(keyword)])
        )
        current = eval(compile(ast.fix_missing_locations(expression), str(runner_path), "eval"), namespace)
        self.assertEqual(current.amtb_waiting_prefills, 3)
        received.amtb_waiting_prefills = 0
        self.assertEqual(current.amtb_waiting_prefills, 3)
        del received.amtb_waiting_prefills
        unknown = eval(compile(ast.fix_missing_locations(expression), str(runner_path), "eval"), namespace)
        self.assertIsNone(unknown.amtb_waiting_prefills)
        self.assertIsNone(namespace["AscendInputBatch"]().amtb_waiting_prefills)

    def test_default_off_is_unchanged_and_profile_all_static_capacities_use_common_g3(self):
        scheduler, _, _, _ = self.make(mode="OFF", profile=None)
        scheduler.schedule()
        self.assertIsNone(scheduler._amtb_reservation)
        self.assertNotIn("allocate_slots", vars(scheduler.kv_cache_manager))
        self.assertEqual(len(scheduler.running), 8)
        for budget in (15, 24, 32, 48):
            scheduler, _, requests, _ = self.make(mode="OFF", budget=budget)
            result = scheduler.schedule()
            self.assertEqual((len(scheduler.running), scheduler.native_calls), (1, 1))
            self.assertEqual(scheduler.native_spec_tokens, budget)
            self.assertEqual(result.num_scheduled_tokens, {requests[0].request_id: requests[0].num_tokens})
            self.assertEqual(len(result.scheduled_new_reqs), 1)
            self.assertEqual(result.num_spec_tokens_to_schedule, 15)
            self.assertEqual(scheduler.num_spec_tokens, 15)
            self.assertFalse(scheduler._tree_single_prefill)
            self.assertFalse(scheduler._tree_decode_only)
            self.assertIsNone(scheduler._amtb_reservation)
            self.assertNotIn("allocate_slots", vars(scheduler.kv_cache_manager))

    def test_native24_does_not_enable_ON_C24_or_unknown_capacities(self):
        with self.assertRaisesRegex(ValueError, "native C48"):
            self.make(mode="ON", budget=24)
        for budget in (0, 16, 23, 25, 49):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "fixed H15"):
                self.make(mode="OFF", budget=budget)

    def test_native24_keeps_eager_sync_queue_and_no_padding_guards(self):
        for change in ("eager", "async", "chunked", "prefix", "queue", "padding"):
            scheduler, _, requests, _ = self.make(mode="OFF", budget=24)
            if change == "eager":
                scheduler.vllm_config.model_config.enforce_eager = False
            elif change == "async":
                scheduler.scheduler_config.async_scheduling = True
            elif change == "chunked":
                scheduler.scheduler_config.enable_chunked_prefill = True
            elif change == "prefix":
                scheduler.vllm_config.cache_config.enable_prefix_caching = True
            elif change == "queue":
                scheduler.waiting = deque(scheduler.waiting)
            else:
                requests[0].num_output_placeholders = 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                scheduler.schedule()
            self.assertEqual(scheduler.native_calls, 0)
            self.assertEqual(scheduler.kv_cache_manager.calls, 0)
            self.assertIsNotNone(scheduler._tree_schedule_failed)

    def test_all_native_capacities_restore_depth_and_flags_after_native_exception(self):
        for budget in (15, 24, 32, 48):
            scheduler, _, _, _ = self.make(mode="OFF", budget=budget)
            scheduler.raise_native = True
            with self.subTest(budget=budget), self.assertRaisesRegex(RuntimeError, "native schedule failed"):
                scheduler.schedule()
            self.assertEqual(scheduler.native_calls, 1)
            self.assertEqual(scheduler.native_spec_tokens, budget)
            self.assertEqual(scheduler.num_spec_tokens, 15)
            self.assertFalse(scheduler._tree_single_prefill)
            self.assertFalse(scheduler._tree_decode_only)
            with self.assertRaisesRegex(ValueError, "previous finite8"):
                scheduler.schedule()
            self.assertEqual(scheduler.native_calls, 1)

    def test_real_native_controls_isolate_and_zero_admission_uses_one_decode_fallback(self):
        scheduler, _, _, _ = self.make(mode="OFF")
        scheduler.zero_native = True
        scheduler.schedule()
        scheduler.zero_native = False
        result = scheduler.schedule()
        self.assertFalse(result.scheduled_new_reqs)
        self.assertEqual(scheduler.native_calls, 2)
        scheduler.schedule()
        self.assertEqual(len(scheduler.running), 1)
        scheduler.schedule()
        self.assertEqual(scheduler.native_running_index, 1)
        self.assertEqual(len(scheduler.running), 2)

    def test_continuous_successful_prefills_yield_decode_even_after_first_token_retirement(self):
        scheduler_path, _, _, _ = native_sources()
        stop_path = scheduler_path.with_name("utils.py")
        stop_body = next(
            node
            for node in ast.parse(stop_path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "check_stop"
        )
        stop_namespace = {"RequestStatus": NS(FINISHED_STOPPED="stop", FINISHED_LENGTH_CAPPED="length")}
        compile_module([stop_body], stop_path, stop_namespace)
        for mode in ("OFF", "ON"):
            for finish_reason in (None, "stop", "length"):
                with self.subTest(mode=mode, finish_reason=finish_reason):
                    scheduler, _, requests, _ = self.make(mode=mode, profile="continuous_v2", count=4)
                    old = requests[0]
                    scheduler.schedule()
                    old.spec_token_ids = [7] * (48 if mode == "OFF" else 32)
                    old_publication = old.spec_token_ids[:]
                    for newcomer in requests[1:-1]:
                        joined = scheduler.schedule()
                        self.assertEqual(joined.scheduled_new_reqs, [newcomer])
                        newcomer.spec_token_ids = [8] * (48 if mode == "OFF" else 15)
                        new_publication = newcomer.spec_token_ids[:]
                        if finish_reason is not None:
                            newcomer.pooling_params = None
                            newcomer.output_token_ids, newcomer.num_output_tokens = [2], 1
                            newcomer.sampling_params.eos_token_id = 2 if finish_reason == "stop" else 3
                            newcomer.sampling_params.stop_token_ids = []
                            newcomer.max_tokens = 64 if finish_reason == "stop" else 1
                            self.assertTrue(stop_namespace["check_stop"](newcomer, 2048))
                            self.assertEqual(newcomer.status, finish_reason)
                            scheduler.running.remove(newcomer)
                            newcomer.finished = True
                            self.assertEqual(scheduler._free_request(newcomer), (None, None))
                        self.assertTrue(scheduler.waiting)
                        waiting = [request.request_id for request in scheduler.waiting]
                        decoded = scheduler.schedule()
                        self.assertFalse(decoded.scheduled_new_reqs)
                        self.assertEqual(scheduler.native_running_index, 0)
                        self.assertIn(old, scheduler.running)
                        self.assertEqual([request.request_id for request in scheduler.waiting], waiting)
                        self.assertEqual(old.spec_token_ids, old_publication)
                        self.assertEqual(newcomer.spec_token_ids, new_publication)
                        self.assertEqual(scheduler.native_spec_tokens, 48)
                        self.assertEqual(scheduler.num_spec_tokens, 15)

    def test_actual_greedy_and_exact_eight_are_checked_before_native(self):
        for change in ("temperature", "sampling_type", "n"):
            scheduler, _, requests, _ = self.make()
            setattr(
                requests[0].sampling_params,
                change,
                {"temperature": 0.5, "sampling_type": NS(name="RANDOM"), "n": 2}[change],
            )
            with self.assertRaisesRegex(ValueError, "greedy"):
                scheduler.schedule()
            self.assertEqual(scheduler.native_calls, 0)
            self.assertEqual(scheduler.kv_cache_manager.calls, 0)
        scheduler, _, _, _ = self.make(count=7)
        with self.assertRaisesRegex(ValueError, "exactly eight"):
            scheduler.schedule()
        self.assertEqual(scheduler.native_calls, 0)

    def test_paused_partial_queue_does_not_declare_a_cohort(self):
        scheduler, helper, _, _ = self.make(count=3)
        scheduler._pause_state.name = "PAUSED_ALL"
        scheduler.schedule()
        self.assertIsNone(helper.active_cohort)
        self.assertEqual(scheduler.kv_cache_manager.calls, 0)

    def test_real_free_body_runs_first_and_final_receipt_requires_returned_stock(self):
        scheduler, helper, requests, namespace = self.make()
        for _ in range(8):
            scheduler.schedule()
        self.assertEqual(scheduler.kv_cache_manager.calls, 8)
        for request in requests:
            self.assertTrue(all(request.request_id in m.req_to_blocks for m in helper._managers))
            scheduler.running.remove(request)
            request.finished = True
            self.assertEqual(scheduler._free_request(request), (None, None))
        self.assertIsNone(helper.active_cohort)
        self.assertEqual(helper.last_cohort_receipt["F"], 2024)
        self.assertEqual(helper.last_cohort_receipt["P"], 0)
        self.assertEqual(len(scheduler.finished_req_ids), 8)
        self.assertEqual(scheduler.requests, {})
        namespace["logger"].info.assert_called_once()
        helper.begin_cohort("next", ["new" + str(i) for i in range(8)])

    def test_native_exception_is_sticky_and_restores_flags_and_depth(self):
        scheduler, helper, _, _ = self.make()
        scheduler.raise_native = True
        with self.assertRaisesRegex(RuntimeError, "native schedule failed"):
            scheduler.schedule()
        self.assertFalse(scheduler._tree_single_prefill)
        self.assertFalse(scheduler._tree_decode_only)
        self.assertEqual(scheduler.num_spec_tokens, 15)
        self.assertIsNotNone(helper.receipt()["failed"])
        with self.assertRaisesRegex(ValueError, "previous finite8"):
            scheduler.schedule()
        self.assertEqual(scheduler.native_calls, 1)

    def test_deferred_free_does_not_emit_a_success_receipt(self):
        scheduler, helper, requests, namespace = self.make()
        for _ in range(8):
            scheduler.schedule()
        request = requests[0]
        scheduler.running.remove(request)
        request.finished = True
        with self.assertRaisesRegex(stock.reservation.ReservationError, "still owns"):
            scheduler._free_request(request, delay_free_blocks=True)
        self.assertIsNotNone(helper.active_cohort)
        self.assertIsNone(helper.last_cohort_receipt)
        namespace["logger"].info.assert_not_called()
        self.assertIsNotNone(scheduler._tree_schedule_failed)

    def test_missing_loaded_native_control_is_refused(self):
        scheduler, _, _, namespace = self.make(mode="OFF")
        base = namespace["Scheduler"]
        base.schedule = lambda self, **kwargs: None
        with self.assertRaisesRegex(ValueError, "lacks"):
            prefill.validate_native_controls(scheduler)


if __name__ == "__main__":
    unittest.main()
