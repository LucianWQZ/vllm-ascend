# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AR observability uses the real sampler hook; no model/SDK import required."""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "_target_only_status_cpu", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/runtime_status.py"
)
STATUS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STATUS)


class NativeHandler:
    def __init__(self):
        self._draft_tokens_by_req = {}

    def discard(self, req_id):
        self._draft_tokens_by_req.pop(req_id, None)


class NativeSampler:
    def sample(self, hidden_states, input_batch, grammar_output):
        return hidden_states


def runner_fixture():
    # Compile the real production sample method in a tiny class. Counters are
    # observed by that existing hook, rather than calling observe in the test.
    source = ROOT / "vllm_ascend/worker/v2/model_runner.py"
    module = ast.parse(source.read_text())
    owner = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "sample")
    cls = ast.ClassDef(
        name="Runner",
        bases=[ast.Name(id="NativeSampler", ctx=ast.Load())],
        keywords=[],
        body=[method],
        decorator_list=[],
    )
    compiled = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {"NativeSampler": NativeSampler, "lmhead_tp_enable": lambda: False}
    exec(compile(compiled, str(source), "exec"), namespace)
    runner = namespace["Runner"]()
    runner.speculative_config = runner.speculator = runner.tree_shape = None
    runner.num_speculative_steps = 0
    runner.tree_runtime_counters = runner.execute_model_state = None
    runner.draft_tokens_handler = NativeHandler()
    runner.req_states = SimpleNamespace(req_id_to_index={})
    runner.model_config = SimpleNamespace(enforce_eager=True)
    runner.cudagraph_manager = SimpleNamespace(graphs={})
    # A bound source-bearing method, as on the real ModelRunner.
    runner.execute_model = NativeSampler.sample.__get__(runner)
    return runner


class TestTargetOnlyStatus(unittest.TestCase):
    def worker(self):
        return SimpleNamespace(model_runner=runner_fixture(), rank=1, device="npu:1")

    def test_actual_resource_capacity_uses_initialized_pool_and_allocated_shape(self):
        worker = self.worker()
        runner = worker.model_runner
        runner.kv_cache_config = SimpleNamespace(num_blocks=2176)
        runner.req_states.all_token_ids = SimpleNamespace(gpu=SimpleNamespace(shape=(8, 2048)))
        # Deliberately different requested controls cannot substitute for allocation.
        runner.cache_config = SimpleNamespace(num_gpu_blocks_override=9999, num_gpu_blocks=9999)
        runner.model_config.max_model_len = runner.max_model_len = 8192
        runner.scheduler_config = SimpleNamespace(max_num_seqs=64)
        runner.max_num_reqs = 64
        status = STATUS.target_only_status(worker)
        self.assertEqual(status["resource_limits"], dict(num_blocks=2176, max_num_seqs=8, max_model_len=2048))
        self.assertIsNone(status["calibration_identity"])
        self.assertFalse(status["speculative_enabled"])

    def test_missing_or_invalid_observations_remain_unknown(self):
        worker = self.worker()
        runner = worker.model_runner
        runner.cache_config = SimpleNamespace(num_gpu_blocks_override=2176)
        runner.max_num_reqs, runner.max_model_len = 8, 2048
        self.assertEqual(
            STATUS.target_only_status(worker)["resource_limits"],
            dict(num_blocks=None, max_num_seqs=None, max_model_len=None),
        )
        for blocks, shape, expected in (
            (True, (8, 2048), dict(num_blocks=None, max_num_seqs=8, max_model_len=2048)),
            (2176.0, (8,), dict(num_blocks=None, max_num_seqs=None, max_model_len=None)),
            (-1, (False, -1), dict(num_blocks=None, max_num_seqs=None, max_model_len=None)),
            (2176, None, dict(num_blocks=2176, max_num_seqs=None, max_model_len=None)),
        ):
            runner.kv_cache_config = SimpleNamespace(num_blocks=blocks)
            runner.req_states.all_token_ids = SimpleNamespace(gpu=SimpleNamespace(shape=shape))
            with self.subTest(blocks=blocks, shape=shape):
                self.assertEqual(STATUS.target_only_status(worker)["resource_limits"], expected)

    def test_real_sampler_counts_ar_without_calibration_or_draft_identity(self):
        worker = self.worker()
        first = STATUS.target_only_status(worker)
        batch = SimpleNamespace(
            has_prefill=False,
            num_tokens=3,
            num_tokens_after_padding=4,
            num_reqs=3,
            num_reqs_after_padding=4,
        )
        self.assertEqual(worker.model_runner.sample("actual-sampler-result", batch, None), "actual-sampler-result")
        last = STATUS.target_only_status(worker)
        self.assertEqual(first["counters"]["target_forwards"], 0)
        self.assertEqual(last["counters"]["target_r_histogram"], {"3": 1})
        self.assertEqual(last["counters"]["logical_query_rows"], 3)
        self.assertEqual(last["counters"]["physical_query_rows"], 4)
        self.assertEqual(last["execution_mode"], "target-only")
        self.assertIsNone(last["calibration_identity"])
        self.assertNotIn("loaded_speculator_source", last)
        self.assertEqual(last["proposal_r_budget_histogram"], {})
        with self.assertRaisesRegex(ValueError, "initialized native tree"):
            STATUS.tree_speculation_status(worker)

    def test_zero_budget_drafter_and_live_state_cannot_claim_ar_idle(self):
        for key, value in (
            ("speculative_config", SimpleNamespace(num_speculative_tokens=0)),
            ("speculator", object()),
            ("tree_shape", object()),
            ("num_speculative_steps", 1),
        ):
            worker = self.worker()
            setattr(worker.model_runner, key, value)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "non-speculative V2"):
                STATUS.target_only_status(worker)
        worker = self.worker()
        worker.model_runner.req_states.req_id_to_index["old"] = 0
        with self.assertRaisesRegex(RuntimeError, "before warmup"):
            STATUS.target_only_status(worker)
        worker.model_runner.req_states.req_id_to_index.clear()
        STATUS.target_only_status(worker)
        worker.model_runner.execute_model_state = object()
        with self.assertRaisesRegex(RuntimeError, "must retire"):
            STATUS.target_only_status(worker, synchronize=True)

    def test_actual_worker_device_drain_checks_both_sides_and_keeps_counters(self):
        worker = self.worker()
        STATUS.target_only_status(worker)
        counters = worker.model_runner.tree_runtime_counters
        sync = Mock()
        with patch.dict(sys.modules, {"torch": SimpleNamespace(npu=SimpleNamespace(synchronize=sync))}):
            status = STATUS.target_only_status(worker, synchronize=True)
            sync.assert_called_once_with("npu:1")
            self.assertTrue(status["native_idle_before_synchronize"] and status["native_idle_after_synchronize"])
            self.assertIs(counters, worker.model_runner.tree_runtime_counters)
            sync.side_effect = lambda device: worker.model_runner.req_states.req_id_to_index.update(new=0)
            with self.assertRaisesRegex(RuntimeError, "state changed"):
                STATUS.target_only_status(worker, synchronize=True)


if __name__ == "__main__":
    unittest.main()
