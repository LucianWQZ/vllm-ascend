# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real CPU inference tensors at the registered RPC boundary; no NPU imports."""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


def actual_function(relative, name, owner=None, **namespace):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend" / relative
    tree = ast.parse(source.read_text())
    body = (
        tree.body
        if owner is None
        else next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner).body
    )
    method = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace["torch"] = torch
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class TestLiveReclaimInference(unittest.TestCase):
    def setUp(self):
        self.rpc = actual_function("worker/worker.py", "amtb_live_reclaim", "NPUWorker")
        storage = actual_function("patch/worker/patch_uva.py", "_int64_storage")
        sync = actual_function(
            "patch/worker/patch_uva.py", "_sync_dirty_rows", "UvaBufferWrapper", _int64_storage=storage
        )
        with torch.inference_mode():
            self.buffer = SimpleNamespace(
                _cpu=torch.tensor([[11, 29]], dtype=torch.int32),
                _uva=torch.zeros((1, 2), dtype=torch.int32),
                _use_real_uva=False,
                _dirty_prefix_end=1,
                _modified_indices=set(),
            )
        self.assertTrue(torch.is_inference(self.buffer._uva))
        self.observed = []

        def probe(action):
            self.observed.append((action, torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
            return {"action": action}

        def install(plan):
            probe("install")
            sync(self.buffer)  # FusedStagedWriter's actual int32 content-buffer copy_.
            if plan.get("raise_after_write"):
                raise ValueError("install failed after write")
            return {"installed": True}

        self.observer = SimpleNamespace(
            install=install,
            prepare=lambda plan: probe("prepare"),
            finalize=lambda plan, historical_peak: probe("finalize"),
            hold_narrow=lambda freeze: probe("hold_narrow"),
            status=lambda: probe("status"),
        )
        self.worker = SimpleNamespace(rank=0, model_runner=SimpleNamespace(_live_reclaim=self.observer))

        def create_observer(worker):
            probe("install_observer")
            return self.observer

        def require(value, message):
            if not value:
                raise ValueError(message)

        name = "vllm_ascend.worker.v2.spec_decode.tree.live_reclaim"
        self.dispatch_module = ModuleType(name)
        self.dispatch_module.worker_live_reclaim = actual_function(
            "worker/v2/spec_decode/tree/live_reclaim.py",
            "worker_live_reclaim",
            WorkerLiveReclaim=create_observer,
            require=require,
        )

    def call(self, rpc=None, **kwargs):
        with patch.dict(sys.modules, {self.dispatch_module.__name__: self.dispatch_module}):
            return (self.rpc if rpc is None else rpc)(self.worker, **kwargs)

    def test_install_writes_inference_buffer_and_restores_each_caller_context(self):
        for context in (torch.enable_grad, torch.no_grad, torch.inference_mode):
            with self.subTest(context=context.__name__), context():
                before = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
                self.buffer._dirty_prefix_end = 1
                self.assertEqual(self.call(action="install", plan={}), {"installed": True})
                self.assertEqual(self.observed[-1], ("install", True, False))
                self.assertEqual(self.buffer._uva.tolist(), [[11, 29]])
                self.assertEqual((torch.is_inference_mode_enabled(), torch.is_grad_enabled()), before)

    def test_undecorated_rpc_reproduces_inference_tensor_error_even_without_grad(self):
        undecorated = getattr(self.rpc, "__wrapped__", self.rpc)
        with torch.no_grad():
            self.assertFalse(torch.is_inference_mode_enabled())
            with self.assertRaisesRegex(RuntimeError, "Inplace update to inference tensor outside InferenceMode"):
                self.call(rpc=undecorated, action="install", plan={})
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())

    def test_install_error_propagates_after_write_and_restores_context(self):
        before = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
        with self.assertRaisesRegex(ValueError, "install failed after write"):
            self.call(action="install", plan={"raise_after_write": True})
        self.assertEqual(self.buffer._uva.tolist(), [[11, 29]])
        self.assertEqual((torch.is_inference_mode_enabled(), torch.is_grad_enabled()), before)

    def test_all_rpc_actions_share_the_inference_context(self):
        before = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
        for action in ("prepare", "status", "hold_narrow", "finalize"):
            self.call(action=action, plan={}, historical_peak=48, freeze=True)
            self.assertEqual(self.observed[-1], (action, True, False))
            self.assertEqual((torch.is_inference_mode_enabled(), torch.is_grad_enabled()), before)
        del self.worker.model_runner._live_reclaim
        self.call(action="install_observer")
        self.assertEqual(self.observed[-1], ("install_observer", True, False))
        self.assertEqual((torch.is_inference_mode_enabled(), torch.is_grad_enabled()), before)


if __name__ == "__main__":
    unittest.main()
