# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the fixed-node production entry points without loading the SDK."""

import ast
import copy
import importlib.util
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"
PROFILE = runpy.run_path(str(TREE / "node_profile.py"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def method(path, class_name, name):
    cls = next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)


def config():
    return NS(
        budget=24,
        candidate_size=64,
        backend="megatree",
        amtb="ON",
        amtb_profile=PROFILE["FIXED_NODE_PROFILE"],
        amtb_fixed_budget=None,
        amtb_max_budget=None,
        amtb_calibration_profile=None,
        amtb_live_reclaim=False,
        amtb_node_selector="history_direct_v1",
    )


class FixedNodeTests(unittest.TestCase):
    def test_profile_is_narrow_and_rejects_budget_controls(self):
        for selector in (None, "native", "history_direct_v1"):
            value = vars(config()).copy()
            value["amtb_node_selector"] = selector
            PROFILE["validate_fixed_node_profile"](value)
        for name, value in (
            ("amtb", "OFF"),
            ("budget", 32),
            ("budget", 48),
            ("backend", "fixed_binary_bfs"),
            ("candidate_size", 32),
            ("amtb_node_selector", "unknown"),
            ("amtb_fixed_budget", 24),
            ("amtb_max_budget", 24),
            ("amtb_calibration_profile", {}),
            ("amtb_live_reclaim", True),
        ):
            value_config = vars(config()).copy()
            value_config[name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                PROFILE["validate_fixed_node_profile"](value_config)

    def test_direct_config_defaults_and_execution_identity_cover_selector_sources(self):
        resolve = PROFILE["resolve_node_selector"]
        fixed = vars(config()).copy()
        fixed.pop("amtb_node_selector")
        self.assertEqual(resolve(fixed), "history_direct_v1")
        fixed["amtb_node_selector"] = "native"
        self.assertEqual(resolve(fixed), "native")
        for mode, profile in (("OFF", None), ("ON", "continuous_v2"), ("ON", "finite8_15_32_v1")):
            self.assertEqual(resolve(dict(amtb=mode, amtb_profile=profile)), "native")

        source = TREE / "runtime_profile.py"
        function = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "backend_source_files"
        )
        namespace = {"Path": Path}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        paths = namespace["backend_source_files"](TREE)
        for path in (
            TREE / "history_selector.py",
            TREE / "node_profile.py",
            ROOT / "vllm_ascend/ops/triton/spec_decode/tree/history_direct.py",
            ROOT / "vllm_ascend/ops/triton/spec_decode/tree/history_index.py",
            ROOT / "vllm_ascend/ops/triton/spec_decode/tree/history_index_layout.py",
            ROOT / "vllm_ascend/ops/triton/spec_decode/tree/history_seed.py",
        ):
            self.assertIn(path, paths)

    def test_real_runtime_validator_keeps_shared_limits(self):
        node_module = ModuleType("vllm_ascend.worker.v2.spec_decode.tree.node_profile")
        node_module.__dict__.update({key: value for key, value in PROFILE.items() if not key.startswith("__")})
        torch = ModuleType("torch")
        torch.bfloat16 = object()
        runtime = NS(
            use_v2_model_runner=True,
            speculative_config=NS(
                use_dflash=lambda: True,
                draft_model_config=NS(architectures=["DFlash2DraftModel"]),
                num_speculative_tokens=15,
                enable_adaptive_verification=False,
                uses_dynamic_speculative_decoding=lambda: False,
                prefill_context_kv_only=False,
                draft_decode_context_parallel_size=1,
                enforce_eager=True,
            ),
            model_config=NS(
                architectures=["Qwen3_5ForConditionalGeneration"],
                dtype=torch.bfloat16,
                enforce_eager=True,
                max_model_len=2048,
            ),
            parallel_config=NS(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                tensor_parallel_size=2,
                data_parallel_size=1,
                enable_fault_tolerance=False,
            ),
            scheduler_config=NS(async_scheduling=False, enable_chunked_prefill=False, max_num_seqs=8),
            cache_config=NS(kv_cache_memory_bytes=None, enable_prefix_caching=False),
            kv_transfer_config=None,
            ec_transfer_config=None,
            lora_config=None,
        )
        function = method(ROOT / "vllm_ascend/ascend_config.py", "TreeSpecConfig", "validate_runtime")
        namespace = {"VllmConfig": object}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "validate_runtime", "exec"), namespace)
        with patch.dict(sys.modules, {node_module.__name__: node_module, "torch": torch}):
            namespace["validate_runtime"](config(), runtime)
            for parent, field, value in (
                ("parallel_config", "tensor_parallel_size", 1),
                ("model_config", "enforce_eager", False),
                ("model_config", "max_model_len", 4096),
                ("scheduler_config", "async_scheduling", True),
                ("scheduler_config", "enable_chunked_prefill", True),
                ("scheduler_config", "max_num_seqs", 9),
                ("cache_config", "enable_prefix_caching", True),
                ("cache_config", "kv_cache_memory_bytes", 1024),
            ):
                target = getattr(runtime, parent)
                previous = getattr(target, field)
                setattr(target, field, value)
                try:
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        namespace["validate_runtime"](config(), runtime)
                finally:
                    setattr(target, field, previous)
            old_continuous = config()
            old_continuous.amtb_profile = "continuous_v2"
            old_continuous.amtb_fixed_budget = 24
            with self.assertRaises(ValueError):
                namespace["validate_runtime"](old_continuous, runtime)

    def test_scheduler_calls_native_allocator_and_mixed_schedule_without_reservation(self):
        class NativeKV:
            def __init__(self):
                self.calls = []
                self.coordinator = NS(single_type_managers=[NS(block_size=16, kv_cache_spec=object())])

            def allocate_slots(self, request, width):
                self.calls.append((request, width))
                return "native-allocation"

        class NativeScheduler:
            def __init__(self, vllm_config):
                self.vllm_config = vllm_config
                self.kv_cache_manager = NativeKV()
                self.num_lookahead_tokens, self.num_spec_tokens = 15, 15
                self.running, self.waiting = ["resident"], ["new-prefill"]
                self.schedule_calls = []

            def schedule(self, throttle_prefills=False):
                self.schedule_calls.append(
                    (self.num_spec_tokens, throttle_prefills, tuple(self.running), tuple(self.waiting))
                )
                allocation = self.kv_cache_manager.allocate_slots("resident", self.num_spec_tokens)
                return NS(allocation=allocation)

        path = ROOT / "vllm_ascend/core/tree_scheduler.py"
        cls = ast.ClassDef(
            name="TreeScheduler",
            bases=[ast.Name(id="Scheduler", ctx=ast.Load())],
            keywords=[],
            body=[method(path, "TreeScheduler", name) for name in ("__init__", "schedule")],
            decorator_list=[],
        )
        namespace = dict(
            PROFILE,
            Scheduler=NativeScheduler,
            SchedulerOutput=object,
            MambaSpec=type("MambaSpec", (), {}),
            require=require,
            cdiv=lambda a, b: (a + b - 1) // b,
            TreeShape=NS(from_config=lambda cfg: NS(draft_node_budget=24, target_verification_width=25)),
            get_tree_spec_config=lambda cfg: cfg,
            logger=NS(info=lambda *args: None),
        )
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
        for selector in ("native", "history_direct_v1"):
            cfg = config()
            cfg.amtb_node_selector = selector
            scheduler = namespace["TreeScheduler"](cfg)
            allocator = scheduler.kv_cache_manager.allocate_slots.__func__
            output = scheduler.schedule(throttle_prefills=True)
            self.assertIs(allocator, NativeKV.allocate_slots)
            self.assertNotIn("allocate_slots", vars(scheduler.kv_cache_manager))
            self.assertEqual(scheduler.kv_cache_manager.calls, [("resident", 24)])
            self.assertEqual(scheduler.schedule_calls, [(24, True, ("resident",), ("new-prefill",))])
            self.assertEqual(output.allocation, "native-allocation")
            self.assertEqual(output.num_spec_tokens_to_schedule, 15)
            self.assertEqual(scheduler.num_spec_tokens, 15)
            self.assertFalse(scheduler._tree_finite_profile)
            self.assertFalse(scheduler._tree_continuous_profile)
            self.assertIsNone(scheduler._amtb_reservation)
            self.assertIsNone(scheduler.after_engine_step)

    def test_speculator_initialization_creates_no_budget_controller(self):
        path = TREE / "speculator.py"
        init = copy.deepcopy(method(path, "AscendDFlash2TreeSpeculator", "__init__"))
        cut = next(
            index
            for index, node in enumerate(init.body)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Attribute) and target.attr == "tree_draft_tokens_handler"
                for target in node.targets
            )
        )
        init.body = init.body[:cut]
        cls = ast.ClassDef(
            name="AscendDFlash2TreeSpeculator",
            bases=[ast.Name(id="Base", ctx=ast.Load())],
            keywords=[],
            body=[init],
            decorator_list=[],
        )

        class Base:
            def __init__(self, *args):
                self.use_local_argmax_reduction, self.max_num_reqs = False, 8

        history = ModuleType("vllm_ascend.worker.v2.spec_decode.tree.history_selector")
        history.RequestLocalHistory = lambda slots, device: NS(slots=slots, device=device)
        cfg = config()
        namespace = dict(
            PROFILE,
            Base=Base,
            VllmConfig=object,
            torch=NS(device=object),
            get_ascend_config=lambda: NS(tree_spec_config=cfg),
            tree_backend=lambda name: NS(capabilities=lambda capacity: (name, capacity)),
            CONTINUOUS_PROFILE="continuous_v2",
        )
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
        with patch.dict(sys.modules, {history.__name__: history}):
            for selector in (None, "native", "history_direct_v1"):
                cfg.amtb_node_selector = selector
                speculator = namespace["AscendDFlash2TreeSpeculator"](object(), "npu:0")
                self.assertIsNone(speculator.adaptive_budget)
                self.assertEqual(speculator.backend_capabilities, ("megatree", 24))
                self.assertEqual(speculator.node_selector is None, selector == "native")

    def test_real_builder_dispatches_fixed_n24_without_controller(self):
        path = TREE / "mega_tree_builder.py"
        cls = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "DFlash2MegaTreeBuilder"
        )
        namespace = dict(torch=NS(Tensor=object), TreeLayout=object, AdaptiveTreeBudget=object)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
        builder = namespace[cls.name].__new__(namespace[cls.name])
        builder.common_top64, builder.adaptive_budget, builder.allow_continuous_budget = True, None, False
        score_calls = []
        builder.sorted_child_scores = lambda *args: score_calls.append(1) or ("values", "slots")
        native = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.mega_tree")
        native.build_dflash2_tree = lambda *args: self.fail("Unexpected default Top32 selector")
        common = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree")
        common.build_tree_from_sorted_child_scores = lambda *args, **kwargs: kwargs
        candidate = NS(shape=(4, 15, 64), contiguous=lambda: "candidate")
        output = NS(tokens=NS(shape=(4, 24)))
        selector = NS(supported_budgets=(24,), build=lambda *args: ("history", args[4].tokens.shape[1]))
        with patch.dict(sys.modules, {native.__name__: native, common.__name__: common}):
            self.assertEqual(
                builder.build(candidate, None, None, None, output),
                dict(selection_budget=24, allow_continuous_budget=False),
            )
            self.assertEqual(
                builder.build(candidate, None, None, None, output, node_selector=selector, selection_context=object()),
                ("history", 24),
            )
        self.assertEqual(score_calls, [1, 1])

    def test_frontend_on_selects_nodes_without_changing_native_default(self):
        path = ROOT / "benchmarks/amtb/run_continuous.py"
        function = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "tree_configuration"
        )
        namespace = dict(
            Path=Path,
            __file__=str(path),
            importlib=importlib,
            common=NS(require=require),
            backend_module=lambda: NS(tree_backend=lambda name: NS(name=name, experimental=False)),
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        args = NS(
            amtb="ON",
            hard_budget_cap=None,
            native_budget=24,
            tree_backend="megatree",
            native_selector="native",
            amtb_profile=PROFILE["FIXED_NODE_PROFILE"],
            node_selector=None,
            fixed_budget=None,
            calibration_profile=None,
            live_reclaim=False,
            target_only=False,
        )
        self.assertEqual(namespace["tree_configuration"](args)["amtb_node_selector"], "history_direct_v1")
        args.node_selector = "native"
        self.assertEqual(namespace["tree_configuration"](args)["amtb_node_selector"], "native")
        args.amtb = "OFF"
        with self.assertRaises(ValueError):
            namespace["tree_configuration"](args)
        args.amtb, args.target_only = "ON", True
        with self.assertRaises(ValueError):
            namespace["tree_configuration"](args)
        args.amtb, args.amtb_profile, args.target_only = "OFF", "continuous_v2", False
        self.assertIsNone(namespace["tree_configuration"](args)["amtb_profile"])


if __name__ == "__main__":
    unittest.main()
