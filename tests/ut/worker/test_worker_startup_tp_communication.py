# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU startup-order tests; no device initialization or model loading."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


def init_device_method():
    # Compile the actual method while keeping host tests independent of NPU
    # import-time registration and the rest of the device runtime.
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/worker.py"
    tree = ast.parse(source.read_text())
    worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUWorker")
    method = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "init_device")
    return ast.Module(body=[method], type_ignores=[])


class TestStartupTPCommunication(unittest.TestCase):
    def startup(self, *, tp_size=2, tp_rank=0, group_size=2, global_rank=0, result=3, mode="OFF"):
        events = []
        group = object()

        def make_tensor(values, *, dtype, device):
            self.assertEqual(values, [tp_rank + 1])
            self.assertEqual(dtype, "bfloat16")
            self.assertEqual(device, "npu:13")
            events.append("tensor")

            def item():
                events.append("readback")
                return result

            return SimpleNamespace(item=item)

        def rank(*, group):
            self.assertIs(group, actual_group.device_group)
            events.append("tp_rank")
            return tp_rank

        def size(*, group):
            self.assertIs(group, actual_group.device_group)
            return group_size

        def all_reduce(tensor, *, group, op):
            self.assertIs(group, actual_group.device_group)
            self.assertEqual(op, "SUM")
            events.append("all_reduce")

        def get_group():
            events.append("tp_group")
            return actual_group

        def initialize():
            events.append("native_init_device")
            return "npu:13"

        actual_group = SimpleNamespace(device_group=group)
        config = SimpleNamespace(speculative_config=None if mode == "AR" else mode, amtb=mode)
        worker = SimpleNamespace(
            _init_device=initialize,
            use_v2_model_runner=False,
            vllm_config=config,
            rank=global_rank,
            local_rank=13,
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        )
        namespace = dict(
            torch=SimpleNamespace(
                tensor=make_tensor,
                bfloat16="bfloat16",
                distributed=SimpleNamespace(
                    get_rank=rank, get_world_size=size, all_reduce=all_reduce, ReduceOp=SimpleNamespace(SUM="SUM")
                ),
                npu=SimpleNamespace(synchronize=lambda device: events.append("synchronize")),
            ),
            register_ascend_fla_customop=lambda: events.append("register_fla"),
            init_workspace_manager=lambda device, count: events.append("workspace"),
            NPUModelRunner=lambda conf, device: events.append("model_runner_created"),
            report_usage_stats=lambda conf: events.append("usage"),
            get_tp_group=get_group,
        )
        exec(compile(init_device_method(), "actual_NPUWorker_init_device", "exec"), namespace)
        return lambda: namespace["init_device"](worker), events

    def test_all_control_modes_warm_once_after_original_initialization(self):
        for mode in ("OFF", "ON", "auto_fixed", "fixed_calibration", "AR"):
            with self.subTest(mode=mode):
                start, events = self.startup(mode=mode)
                start()
                self.assertEqual(
                    events,
                    [
                        "native_init_device",
                        "register_fla",
                        "workspace",
                        "model_runner_created",
                        "usage",
                        "tp_group",
                        "tp_rank",
                        "tensor",
                        "all_reduce",
                        "synchronize",
                        "readback",
                    ],
                )

    def test_non_tp2_keeps_original_path(self):
        for tp_size in (1, 4, 8):
            with self.subTest(tp_size=tp_size):
                start, events = self.startup(tp_size=tp_size)
                start()
                self.assertEqual(
                    events,
                    [
                        "native_init_device",
                        "register_fla",
                        "workspace",
                        "model_runner_created",
                        "usage",
                    ],
                )

    def test_uses_device_group_rank_instead_of_global_or_physical_rank(self):
        start, events = self.startup(tp_rank=1, global_rank=7)
        start()
        self.assertNotIn("usage", events)
        self.assertEqual(events[-4:], ["tensor", "all_reduce", "synchronize", "readback"])

    def test_bad_group_is_rejected_before_collective(self):
        for kwargs in (dict(group_size=1), dict(group_size=4), dict(tp_rank=2)):
            with self.subTest(kwargs=kwargs):
                start, events = self.startup(**kwargs)
                with self.assertRaisesRegex(RuntimeError, "valid TP2 device group"):
                    start()
                self.assertNotIn("tensor", events)
                self.assertNotIn("all_reduce", events)

    def test_wrong_sum_fails_after_synchronized_readback(self):
        start, events = self.startup(result=2)
        with self.assertRaisesRegex(RuntimeError, "returned 2.0, expected 3"):
            start()
        self.assertEqual(events[-3:], ["all_reduce", "synchronize", "readback"])


if __name__ == "__main__":
    unittest.main()
