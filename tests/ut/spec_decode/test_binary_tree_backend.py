# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host algorithm/contracts only; no NPU correctness or performance claim."""

import ast
import copy
import heapq
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = load("_binary_capabilities_cpu", TREE / "calibration_profile.py")
T = load("_binary_template_cpu", TREE / "binary_template.py")
A = load("_binary_budget_cpu", TREE / "adaptive_budget.py")
F = load("_binary_calibration_fixture", ROOT / "tests/ut/spec_decode/test_tree_budget_calibration.py")
P = load("_binary_publication_fixture", ROOT / "tests/ut/spec_decode/test_adaptive_tree_budget.py")


def lattice():
    ids = [[depth * 1000 + slot for slot in range(64)] for depth in range(15)]
    slots = [
        [[(parent * 7 + depth * 3 + rank) % 64 for rank in range(64)] for parent in range(64)] for depth in range(15)
    ]
    return ids, slots


class TestBinaryTreeBackend(unittest.TestCase):
    def test_binary_templates_are_closed_with_exact_links_and_cleared_tails(self):
        for budget in (15, 24, 32, 48):
            with self.subTest(budget=budget):
                tree = T.binary_template(budget)
                children = {node: [] for node in range(49)}
                for node in range(1, 49):
                    index = node - 1
                    if node > budget:
                        self.assertEqual((tree.parents[index], tree.depths[index]), (0, 0))
                        self.assertFalse(any(tree.visibility[index]))
                        continue
                    parent = tree.parents[index]
                    self.assertLess(parent, node)
                    children[parent].append(node)
                    self.assertEqual(tree.depths[index], 1 if parent == 0 else tree.depths[parent - 1] + 1)
                    ancestors, current = {node}, parent
                    while current:
                        ancestors.add(current)
                        current = tree.parents[current - 1]
                    self.assertEqual(tree.visibility[index], tuple(column in ancestors for column in range(1, 49)))
                    for cutoff in range(node, budget + 1):
                        self.assertTrue(all(ancestor <= cutoff for ancestor in ancestors))
                self.assertLessEqual(max(tree.depths), 15)
                for parent, expected in children.items():
                    actual, node = [], tree.first_child[parent]
                    while node != -1:
                        self.assertNotIn(node, actual)
                        actual.append(node)
                        node = tree.next_sibling[node]
                    self.assertEqual(actual, expected)
                self.assertEqual(tree.next_sibling[0], -1)

    def test_reference_uses_parent_candidate_slot_not_parent_node_id(self):
        ids, slots = lattice()
        for budget in (15, 24):
            tree = T.binary_bfs_reference(ids, slots, budget)
            for node in range(1, budget + 1):
                path, current = [], node
                while current:
                    path.append(0 if current % 2 else 1)
                    current = (current - 1) // 2
                selected = 0
                for depth, rank in enumerate(reversed(path)):
                    selected = (selected * 7 + depth * 3 + rank) % 64
                self.assertEqual(tree["tokens"][node - 1], ids[len(path) - 1][selected])
            self.assertEqual(tree["tokens"][budget:], [0] * (48 - budget))

    def test_high_score_deep_chain_differs_from_binary_breadth_first(self):
        ids = [[depth * 1000 + slot for slot in range(64)] for depth in range(15)]
        slots = [[list(range(64)) for _ in range(64)] for _ in range(15)]
        # Every local rank0 edge has log-score -.001; siblings are <= -8.
        # An independent global frontier therefore spends N15 on one H15 path.
        frontier, best_tokens = [(0.001, 0, 0)], []
        for _ in range(15):
            negative_score, depth, slot = heapq.heappop(frontier)
            best_tokens.append(ids[depth][slot])
            if slot < 63:
                heapq.heappush(frontier, (negative_score + 8.0, depth, slot + 1))
            if depth + 1 < 15:
                heapq.heappush(frontier, (negative_score + 0.001, depth + 1, 0))
        binary = T.binary_bfs_reference(ids, slots, 15)
        self.assertEqual(best_tokens, [depth * 1000 for depth in range(15)])
        self.assertIn(ids[0][1], binary["tokens"][:15])
        self.assertNotIn(ids[0][1], best_tokens)
        self.assertNotEqual(set(binary["tokens"][:15]), set(best_tokens))

    def test_backend_descriptions_do_not_enable_unqualified_actions(self):
        caps = C.tree_backend("fixed_binary_bfs").capabilities(48)
        self.assertEqual(caps.budgets, (15, 24))
        for n in caps.budgets:
            plan = caps.plan(n)
            self.assertEqual(
                (plan.build_budget, plan.verify_budget, plan.storage_capacity, plan.horizon), (n, n, 48, 15)
            )
        for n in (32, 48):
            with self.assertRaises(ValueError):
                caps.plan(n)
        for capacity in (15, 24, 32):
            with self.assertRaises(ValueError):
                C.tree_backend("fixed_binary_bfs").capabilities(capacity)
        with self.assertRaisesRegex(ValueError, "Unknown tree backend"):
            C.tree_backend("renamed-best-first")
        self.assertEqual(C.tree_backend().capabilities(48), C.megatree_capabilities(48))

    def test_profile_is_backend_specific_and_source_identity_stays_strict(self):
        caps, band = C.tree_backend("fixed_binary_bfs").capabilities(48), C.LoadBand("low", 1, 4, 2048)
        rows = [
            C.BudgetMeasurement("low", n, "same-input", wall, 100, 1, 1, True, 1, n, 48)
            for n, wall in ((15, 2), (24, 1))
        ]
        profile, _ = C.calibrate_profile(F.identity(), caps, (band,), rows, fallback_budget=15)
        data = profile.to_dict()
        loaded = C.BudgetProfile.from_dict(data, F.identity(), caps)
        self.assertEqual(loaded.choose(1, False, 128, (15, 24)), 24)
        with self.assertRaisesRegex(ValueError, "capability mismatch"):
            C.BudgetProfile.from_dict(data, F.identity(), C.megatree_capabilities(48))
        other_source = F.identity()
        other_source["backend_revision"] = "different-kernel-source"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            C.BudgetProfile.from_dict(data, other_source, caps)

    def test_continuous_feasibility_never_offers_other_backend_actions(self):
        caps = C.tree_backend("fixed_binary_bfs").capabilities(48)
        controller = A.ContinuousTreeBudget(24, 8, capabilities=caps)
        controller.configure_capacity(2176)
        self.assertEqual(controller.feasible_budgets(()), (15, 24))
        controller._live_peaks = {f"live-{i}": 15 for i in range(8)}
        self.assertEqual(controller.feasible_budgets(tuple(controller._live_peaks)), (15, 24))
        controller.hard_budget_limit = 15
        self.assertEqual(controller.feasible_budgets(tuple(controller._live_peaks)), (15,))
        with self.assertRaises(ValueError):
            A.ContinuousTreeBudget(32, capabilities=caps)

    def test_production_binary_build_freezes_n_and_supports_native_dummy(self):
        path = TREE / "binary_tree_builder.py"
        namespace = {"DFlash2MegaTreeBuilder": object}
        P._exec_ast([P._selected_class(path, "DFlash2BinaryTreeBuilder", ("build",))], path, namespace)
        builder = namespace["DFlash2BinaryTreeBuilder"]()
        out = SimpleNamespace(tokens=SimpleNamespace(shape=(2, 48)))
        builder.sorted_child_scores = Mock(return_value=("values", "slots"))
        builder.binary = SimpleNamespace(
            capabilities=C.tree_backend("fixed_binary_bfs").capabilities(48), build=Mock(return_value=out)
        )
        ids = SimpleNamespace(shape=(2, 15, 64), contiguous=lambda: "ids")
        controller = SimpleNamespace(active=SimpleNamespace(budget=24), mark_built=Mock())
        builder.adaptive_budget = controller
        self.assertIs(builder.build(ids, "unary", "hidden", "root", out), out)
        self.assertEqual(builder.binary.build.call_args.args[-1], 24)
        controller.mark_built.assert_called_once_with(2, 48)
        controller.active = None
        with self.assertRaisesRegex(RuntimeError, "frozen proposal"):
            builder.build(ids, "unary", "hidden", "root", out)
        builder.adaptive_budget = None
        builder.build(ids, "unary", "hidden", "root", out)
        self.assertEqual(builder.binary.build.call_args.args[-1], 15)
        self.assertEqual(controller.mark_built.call_count, 1)

    def test_runner_rejects_binary_off_and_fixed_32_before_model_load(self):
        benchmark = ROOT / "benchmarks/amtb"
        with patch.object(sys, "path", [str(benchmark), *sys.path]):
            runner = load("_binary_runner_cpu", benchmark / "run_continuous.py")
        args = SimpleNamespace(
            tree_backend="fixed_binary_bfs",
            native_budget=48,
            amtb="ON",
            amtb_profile="continuous_v2",
            fixed_budget=24,
            calibration_profile=None,
            hard_budget_cap=48,
        )
        self.assertEqual(runner.tree_configuration(args)["backend"], "fixed_binary_bfs")
        args.amtb = "OFF"
        with self.assertRaisesRegex(ValueError, "OFF stays native"):
            runner.tree_configuration(args)
        args.amtb, args.fixed_budget = "ON", 32
        with self.assertRaises(ValueError):
            runner.tree_configuration(args)
        args.tree_backend, args.amtb, args.fixed_budget = "megatree", "OFF", None
        self.assertEqual(runner.tree_configuration(args)["budget"], 48)
        args.tree_backend = "unknown"
        with self.assertRaisesRegex(ValueError, "Unknown tree backend"):
            runner.tree_configuration(args)

    def test_actual_config_validator_qualifies_backend_before_model_runner(self):
        path = ROOT / "vllm_ascend/ascend_config.py"
        namespace = {}
        P._exec_ast([P._selected_class(path, "TreeSpecConfig", ("validate_runtime",))], path, namespace)
        validate = namespace["TreeSpecConfig"].validate_runtime
        cfg = SimpleNamespace(
            backend="fixed_binary_bfs",
            budget=48,
            amtb="ON",
            amtb_profile="continuous_v2",
            amtb_fixed_budget=15,
            amtb_max_budget=48,
        )
        runtime = SimpleNamespace(use_v2_model_runner=False)
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.spec_decode.tree.calibration_profile": C}):
            with self.assertRaisesRegex(ValueError, "Model Runner V2"):
                validate(cfg, runtime)
            cfg.amtb = "OFF"
            with self.assertRaisesRegex(ValueError, "native OFF stays MegaTree"):
                validate(cfg, runtime)
            cfg.amtb, cfg.amtb_fixed_budget = "ON", 32
            with self.assertRaisesRegex(ValueError, "not supported"):
                validate(cfg, runtime)
            cfg.backend = "unknown"
            with self.assertRaisesRegex(ValueError, "Unknown tree backend"):
                validate(cfg, runtime)

    def test_source_audit_keeps_active_builder_and_common_source_union(self):
        benchmark = ROOT / "benchmarks/amtb"
        with patch.object(sys, "path", [str(benchmark), *sys.path]):
            runner = load("_binary_source_runner_cpu", benchmark / "run_continuous.py")
        sources = runner.backend_source_files()
        self.assertEqual({path.name for path in sources}, {"mega_tree_builder.py", "binary_tree_builder.py"})
        self.assertTrue(all(path.is_file() and path.parent == TREE for path in sources))
        common = runner.common
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("core", "plugin", "active", "other"):
                (root / name).write_text(name)
            loaded = [{"active": str(root / "active")}]
            modules = {
                "vllm": SimpleNamespace(__file__=str(root / "core"), __version__="fixture"),
                "vllm_ascend": SimpleNamespace(__file__=str(root / "plugin")),
            }
            with (
                patch.dict(sys.modules, modules),
                patch.object(common.importlib.metadata, "version", return_value="fixture"),
                patch.object(common.subprocess, "run", return_value=SimpleNamespace(returncode=1)),
            ):
                audited = common.source_identity(loaded, source_keys=("active",), additional_files=(root / "other",))
            self.assertEqual(
                {Path(row["path"]).name for row in audited["files"]}, {"core", "plugin", "active", "other"}
            )

    def test_active_backend_class_source_and_capabilities_are_checked_before_ready(self):
        backend = C.tree_backend("fixed_binary_bfs")
        caps = backend.capabilities(48)
        path = TREE / backend.builder_source
        namespace = {"DFlash2MegaTreeBuilder": object}
        P._exec_ast([P._selected_class(path, backend.builder_class, ("build",))], path, namespace)
        builder = namespace[backend.builder_class]()
        builder.capabilities = caps
        backend.validate_builder(builder, caps)
        builder.capabilities = C.megatree_capabilities(48)
        with self.assertRaisesRegex(ValueError, "capability mismatch"):
            backend.validate_builder(builder, caps)
        row = dict(
            backend=backend.name,
            loaded_builder_source=str(path),
            loaded_builder_class=backend.builder_class,
            backend_capabilities=C.asdict(caps),
            physical_capacity=48,
        )
        backend.validate_worker(row)
        F.TestCalibrationCollector.setUpClass()
        collector = F.TestCalibrationCollector.collector
        raw = dict(
            args={"tree_backend": backend.name},
            loaded_worker_identity=[dict(row, rank=rank, calibration_identity=F.identity()) for rank in (0, 1)],
        )
        self.assertEqual(collector.actual_identity(raw), F.identity())
        for field, value, message in (
            ("backend", "megatree", "requested backend"),
            ("loaded_builder_class", "DFlash2MegaTreeBuilder", "class/source"),
            ("loaded_builder_source", str(TREE.parent / "other-checkout" / backend.builder_source), "class/source"),
            ("backend_capabilities", C.asdict(C.megatree_capabilities(48)), "capabilities"),
        ):
            damaged = copy.deepcopy(row)
            damaged[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                backend.validate_worker(damaged)
            wrong_raw = copy.deepcopy(raw)
            wrong_raw["loaded_worker_identity"][0][field] = value
            with self.subTest(reader_field=field), self.assertRaisesRegex(ValueError, message):
                collector.actual_identity(wrong_raw)
        foreign = {}
        exec(
            compile(
                "class DFlash2BinaryTreeBuilder:\n    def build(self): pass\n",
                str(TREE.parent / "other-checkout" / backend.builder_source),
                "exec",
            ),
            foreign,
        )
        wrong_file = foreign[backend.builder_class]()
        wrong_file.capabilities = caps
        with self.assertRaisesRegex(ValueError, "class/source"):
            backend.validate_builder(wrong_file, caps)

    def test_collector_keeps_actual_megatree_off48_for_binary_candidates(self):
        F.TestCalibrationCollector.setUpClass()
        collector = F.TestCalibrationCollector.collector
        with tempfile.TemporaryDirectory() as directory:
            root, calls = Path(directory), []
            plan, args = F.TestCalibrationCollector.plan_fixture(root, backend="fixed_binary_bfs", budgets=[15, 24])
            args.plan.write_text(json.dumps(plan))
            args.run = True
            snapshot = [{"rank": rank, "continuous_lifecycle": {}} for rank in (0, 1)]
            service = dict(
                band="low",
                request_file_sha256=collector.common.digest(root / "requests.json"),
                complete_hot_wall_s=1.0,
                runtime_before_by_TP=snapshot,
                retirement={"both_TP_drain": snapshot},
            )

            def launch(argv, output, remaining, journal):
                calls.append(argv)
                if len(calls) > 1:
                    raise RuntimeError("CPU_STOP_AFTER_BINARY_ARGV")
                identity = F.identity()
                identity["resource_limits"]["max_num_seqs"] = 4
                identity["resource_limits"]["num_blocks"] = 1002
                return dict(
                    loaded_worker_identity=[
                        dict(
                            rank=rank,
                            physical_capacity=48,
                            amtb="OFF",
                            backend="megatree",
                            calibration_identity=identity,
                        )
                        for rank in (0, 1)
                    ],
                    eos_identity={"effective_ids": [99]},
                    load_plan=[],
                    warmup_services=[service],
                    services=[service],
                    cold_load_and_ready_s=0.1,
                )

            with (
                patch.object(collector, "launch", side_effect=launch),
                patch.object(collector, "output_signature", return_value=({}, True)),
                patch.object(collector, "native_drained", return_value=True),
                self.assertRaisesRegex(RuntimeError, "CPU_STOP_AFTER_BINARY_ARGV"),
            ):
                collector.collect(args)
            self.assertEqual(calls[0][calls[0].index("--tree-backend") + 1], "megatree")
            self.assertEqual(calls[0][calls[0].index("--amtb") + 1], "OFF")
            self.assertEqual(calls[0][calls[0].index("--native-budget") + 1], "48")
            self.assertEqual(calls[1][calls[1].index("--tree-backend") + 1], "fixed_binary_bfs")
            self.assertFalse((args.output / "profile.json").exists())

    def test_new_kernel_bytes_are_part_of_deployment_identity(self):
        F.TestDeploymentIdentity.setUpClass()
        sources = F.TestDeploymentIdentity.runtime.backend_source_files(TREE)
        for name in ("fixed_binary_bfs.py", "mega_tree.py", "greedy_reject.py", "state_commit.py"):
            self.assertIn(ROOT / "vllm_ascend/ops/triton/spec_decode/tree" / name, sources)
        kernel = ast.parse((ROOT / "vllm_ascend/ops/triton/spec_decode/tree/fixed_binary_bfs.py").read_text())
        build = next(node for node in kernel.body if isinstance(node, ast.ClassDef)).body[-1]
        names = {node.attr for node in ast.walk(build) if isinstance(node, ast.Attribute)}
        self.assertFalse(names & {"cpu", "numpy", "item", "tolist", "synchronize"})
        self.assertNotIn("tensor", names)  # templates are allocated in __init__


if __name__ == "__main__":
    unittest.main()
