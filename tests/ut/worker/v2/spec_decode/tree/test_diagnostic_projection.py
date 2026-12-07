# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU evidence for copy isolation, caps and replay order; never claims NPU qualification."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[6]
SPEC = importlib.util.spec_from_file_location(
    "projection_diagnostic_under_test", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/diagnostic_projection.py"
)
PROJECTION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROJECTION)


class Method:
    def __init__(self):
        self.shapes = []
        self.weight_pointers = []

    def apply(self, layer, x, bias=None):
        self.shapes.append(x.shape[0])
        self.weight_pointers.append(layer.weight.data_ptr())
        return torch.nn.functional.linear(x, layer.weight, bias)


class TestProjectionOperands(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.arange(49 * 4, dtype=torch.float32).view(49, 4) / 53
        self.owner = SimpleNamespace(weight=torch.nn.Parameter(torch.arange(6 * 4, dtype=torch.float32).view(6, 4)))
        self.method = Method()
        self.capture = PROJECTION.ProjectionOperands()

    def prepare(self, directory, *, count=49):
        x = self.x[:count]
        self.capture.begin(self.owner, self.method, self.method.apply, x, None, route={"cpu_fixture_only": True})
        self.capture.finish(self.method.apply(self.owner, x))
        self.capture.save(
            directory / "capture.pt",
            target_rows=[{"request_id": "fixture"}],
            committed_snapshot=directory / "pre.pt",
            layer0_snapshot=directory / "layer0.pt",
        )

    def test_full_cap_is_checked_before_any_copy(self):
        required = (self.x.numel() + self.owner.weight.numel() + 49 * 6) * 4
        capture = PROJECTION.ProjectionOperands(byte_limit=required - 1)
        with self.assertRaisesRegex(ValueError, "before copying"):
            capture.begin(self.owner, self.method, self.method.apply, self.x, None, route={})
        self.assertIsNone(capture.payload)

    def test_A49_B33_A49_use_fresh_unchanged_operands_and_actual_callable(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            self.prepare(Path(directory))
            original = self.owner.weight.detach().clone()
            replay = self.capture.replay(drain=lambda: None)
        self.assertEqual(self.method.shapes, [49, 49, 49, 33, 33, 49])
        self.assertTrue(replay["all_native_M_replays_reproduce_actual_full_output"])
        self.assertTrue(replay["small_M_replays_repeatable"])
        self.assertTrue(all(row["fresh_independent_input_and_weight_bytes_verified"] for row in replay["trials"]))
        self.assertTrue(PROJECTION.bytes_equal(original, self.owner.weight.detach()))
        self.assertTrue(all(pointer != self.owner.weight.data_ptr() for pointer in self.method.weight_pointers[1:]))
        self.assertFalse(replay["physical_state_replay_qualified"])

    def test_native33_has_no_invented_M49_tail(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            self.prepare(Path(directory), count=33)
            replay = self.capture.replay(drain=lambda: None)
        self.assertEqual(self.method.shapes, [33, 33, 33, 33])
        self.assertIsNone(replay["A_native_common33_vs_B33"])
        self.assertFalse(replay["controlled_M_sensitivity_confirmed"])

    def test_weight_mutation_prevents_replay(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            self.prepare(Path(directory))
            with torch.no_grad():
                self.owner.weight.add_(1)
            with self.assertRaisesRegex(ValueError, "original physical weight changed"):
                self.capture.replay(drain=lambda: None)

    def test_replay_before_save_or_twice_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "completed capture"):
            self.capture.replay(drain=lambda: None)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            self.prepare(Path(directory))
            self.capture.replay(drain=lambda: None)
            with self.assertRaisesRegex(ValueError, "completed capture"):
                self.capture.replay(drain=lambda: None)

    def test_non_native_stride_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "logical projection layout"):
            self.capture.begin(self.owner, self.method, self.method.apply, self.x.t().contiguous().t(), None, route={})


if __name__ == "__main__":
    unittest.main()
