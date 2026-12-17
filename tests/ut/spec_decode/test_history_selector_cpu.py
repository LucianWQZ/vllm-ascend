# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU ownership, dispatch and memory contracts; device arithmetic is separate.

Load selected production definitions without importing the NPU SDK, matching
other host-only AMTB tests. These small tensor substitutes exercise ownership
publication and allocation accounting, not GPU/NPU behavior.
"""

import ast
import runpy
import sys
import time
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"
OPS = ROOT / "vllm_ascend/ops/triton/spec_decode/tree"


def definitions(path, names, namespace):
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    if {node.name for node in nodes} != set(names):
        raise AssertionError("Missing production definitions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class Tensor:
    def __init__(self, shape, source=None):
        self.shape, self.source, self.rows = tuple(shape), source, {}

    def numel(self):
        result = 1
        for value in self.shape:
            result *= value
        return result

    def element_size(self):
        return 4

    def untyped_storage(self):
        return NS(nbytes=lambda: self.numel() * self.element_size())

    def view(self, *shape):
        return Tensor(shape, self.source)

    def __getitem__(self, index):
        return self.rows.setdefault(index, NS(copy_=lambda source: None, fill_=lambda value: None))

    def contiguous(self):
        return self


def history_class():
    allocated = [0]

    def allocate(shape, **kwargs):
        result = Tensor(shape)
        allocated[0] += (result.numel() * 4 + 511) // 512 * 512
        return result

    torch = NS(
        Tensor=Tensor,
        device=object,
        int32="int32",
        zeros=allocate,
        full=lambda shape, *args, **kwargs: allocate(shape),
        frombuffer=lambda source, **kwargs: Tensor((len(source),), source),
        npu=NS(
            memory_allocated=lambda device: allocated[0],
            memory_reserved=lambda device: (allocated[0] + 20971519) // 20971520 * 20971520,
        ),
    )
    namespace = runpy.run_path(str(OPS / "history_index_layout.py"))
    definitions(OPS / "history_seed.py", {"FastHistoryIndex"}, namespace)
    namespace.update(HistoryIndex=namespace["FastHistoryIndex"], torch=torch, dataclass=dataclass, time=time)
    definitions(TREE / "history_selector.py", {"RequestLocalHistory", "HistorySelectionContext"}, namespace)
    return namespace["RequestLocalHistory"], torch


class HistorySelectorTests(unittest.TestCase):
    def setUp(self):
        History, self.torch = history_class()
        self.history = History(8, "npu:0")

    def test_hint_words_only_on_unique_prompt_pairs(self):
        namespace = runpy.run_path(str(OPS / "history_index_layout.py"))
        definitions(OPS / "history_seed.py", {"FastHistoryIndex"}, namespace)
        prompt = [8, 1, 2, 3, 4, 9, 1, 2, 3, 5, 9, 1, 2, 3, 5]
        db = namespace["FastHistoryIndex"](prompt, decline_conflicts=True, prefix_hints=True)
        for key, hints, end in [
            ((8, 1), [-1, -1, -1], 2),
            ((3, 4), [8, 1, 2], 5),
            ((2, 3), [-2, 9, 1], -1),
            ((1, 2), [-2, 5, 9], 13),
            ((9, 1, 2, 3), [-1, 9, 1], 14),
        ]:
            offset, _, empty = db._find(key)
            self.assertFalse(empty)
            self.assertEqual(list(db.table[offset + 1 : offset + 4]), hints)
            self.assertEqual(db.table[offset + 7], end)
        self.assertLessEqual(db.entries, 4 * len(prompt))

    def test_copy_index_refuses_conflicts_only_for_full_matching_key(self):
        namespace = runpy.run_path(str(OPS / "history_index_layout.py"))
        definitions(OPS / "history_seed.py", {"FastHistoryIndex"}, namespace)
        prompt = [8, 1, 2, 3, 4, 9, 1, 2, 3, 5, 9, 1, 2, 3, 5]
        for decline in (False, True):
            index = namespace["FastHistoryIndex"](prompt, decline_conflicts=decline)
            for key, follower, position in [((1, 2, 3), 5, -1 if decline else 14),
                                            ((9, 1, 2, 3), 5, 14), ((8, 1, 2, 3), 4, 4)]:
                offset, _, empty = index._find(key)
                self.assertFalse(empty)
                self.assertEqual(list(index.table[offset + 6 : offset + 8]), [follower, position])

    def test_owner_generation_isolated_and_slot_reuse_starts_fresh(self):
        history = self.history
        history.on_admitted("first", 2, [1, 2, 3, 4])
        with self.assertRaises(RuntimeError):
            history.on_admitted("other", 2, [5, 6, 7])
        with self.assertRaises(RuntimeError):
            history.on_admitted("first", 3, [5, 6, 7])
        history.on_removed("first")
        history.on_removed("first")
        history.on_admitted("second", 2, [5, 6, 7])
        self.assertEqual(history.owners, {"second": (2, 2)})
        self.assertEqual(history.by_slot, {2: ("second", 2)})
        states = NS(all_token_ids=NS(gpu=object()), prompt_len=NS(gpu=object()))
        batch = NS(req_ids=["second"], idx_mapping_np=[2], idx_mapping=object())
        context = history.context(batch, states, object(), 16)
        self.assertIs(context.all_token_ids, states.all_token_ids.gpu)
        batch.idx_mapping_np = [3]
        with self.assertRaises(RuntimeError):
            history.context(batch, states, object(), 16)
        history.on_removed("second")
        self.assertFalse(history.owners)
        self.assertFalse(history.by_slot)
        self.assertEqual(history.retirements, 2)

    def test_failed_transfer_or_position_write_never_publishes_owner(self):
        history = self.history
        for target, method in ((history.tables[3], "copy_"), (history.last_positions[3], "fill_")):
            with (
                self.subTest(method=method),
                patch.object(target, method, side_effect=OSError("transfer failed")),
                self.assertRaises(OSError),
            ):
                history.on_admitted("failed", 3, [1, 2, 3, 4])
            self.assertFalse(history.owners)
            self.assertFalse(history.by_slot)
            self.assertNotIn(3, history.generations)
            self.assertEqual(history.admissions, 0)

    def test_persistent_bytes_reserved_and_native_memory_unchanged(self):
        history = self.history
        self.assertEqual(history.status()["persistent_storage_bytes"], 4194752)
        self.assertEqual(history.memory_accounting["allocated_bytes_increase"], 4195328)
        self.assertEqual(history.planner_reserve_bytes, 20971520)
        source = ROOT / "vllm_ascend/worker/worker.py"
        worker_class = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "NPUWorker"
        )
        method = next(
            node
            for node in worker_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "_reserve_node_selection_memory"
        )
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        reserve = namespace[method.name]
        worker = NS(model_runner=NS(speculator=NS(node_selector=history)), requested_memory=100000000)
        profile = NS(non_kv_cache_memory=50000000, native_category="unchanged")
        reserve(worker, profile)
        self.assertEqual(profile.non_kv_cache_memory, 70971520)
        self.assertEqual(worker._node_selection_memory_receipt["unscaled_KV_bytes_after_reserve"], 29028480)
        worker.model_runner.speculator.node_selector = None
        before = vars(profile).copy()
        reserve(worker, profile)
        self.assertEqual(vars(profile), before)

    def test_n24_dispatch_and_other_budgets_explicitly_native(self):
        namespace = dict(torch=self.torch, TreeLayout=object, AdaptiveTreeBudget=object)
        definitions(TREE / "mega_tree_builder.py", {"DFlash2MegaTreeBuilder"}, namespace)
        builder = namespace["DFlash2MegaTreeBuilder"].__new__(namespace["DFlash2MegaTreeBuilder"])
        builder.common_top64, builder.allow_continuous_budget = True, True
        scores, marks, notes = [], [], []
        builder.sorted_child_scores = lambda *args: scores.append(1) or ("values", "slots")
        controller = NS(active=NS(budget=24), mark_built=lambda *args: marks.append(args))
        builder.adaptive_budget = controller
        selector = NS(
            supported_budgets=(24,), build=lambda *args: "history", note_selection=lambda *args: notes.append(args)
        )
        native = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.mega_tree")
        native.build_dflash2_tree = lambda *args, **kwargs: "default"
        common = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree")
        common.build_tree_from_sorted_child_scores = lambda *args, **kwargs: ("native", kwargs["selection_budget"])
        candidate, output = Tensor((4, 15, 64)), NS(tokens=Tensor((4, 48)))
        with patch.dict(sys.modules, {native.__name__: native, common.__name__: common}):
            result = builder.build(
                candidate, None, None, None, output, node_selector=selector, selection_context=object()
            )
            self.assertEqual(result, "history")
            self.assertEqual(scores, [1])
            self.assertEqual(marks, [(4, 48)])
            controller.active.budget = 15
            result = builder.build(
                candidate, None, None, None, output, node_selector=selector, selection_context=object()
            )
            self.assertEqual(result, ("native", 15))
            self.assertEqual(notes, [("native", 15, 4)])
            controller.active.budget = 24
            self.assertEqual(builder.build(candidate, None, None, None, output, node_selector=selector), ("native", 24))
            self.assertEqual(notes, [("native", 15, 4)])
            controller.active = None
            with self.assertRaises(RuntimeError):
                builder.build(candidate, None, None, None, output)

    def test_fast_seed_matches_reference_table_and_incremental_append(self):
        namespace = runpy.run_path(str(OPS / "history_index_layout.py"))
        Reference = namespace["HistoryIndex"]
        definitions(OPS / "history_seed.py", {"FastHistoryIndex"}, namespace)
        for prefix in ([1, 2, 3], [1, 2, 3, 4, 1, 2, 3, 9], list(range(80))):
            reference, fast = Reference(prefix), namespace["FastHistoryIndex"](prefix)
            self.assertEqual(fast.table.tobytes(), reference.table.tobytes())
            self.assertEqual(fast.insert_probes, reference.insert_probes)
            reference.extend(prefix + [7, 8, 9])
            fast.extend(prefix + [7, 8, 9])
            self.assertEqual(fast.table.tobytes(), reference.table.tobytes())

    def test_idle_cache_geometry_deduplicates_aliases(self):
        namespace = {}
        definitions(TREE / "runtime_status.py", {"read_cache_geometry"}, namespace)
        storage = NS(data_ptr=lambda: 123, nbytes=lambda: 128)
        cache = NS(
            device="npu:0",
            untyped_storage=lambda: storage,
            shape=(16,),
            stride=lambda: (1,),
            dtype="bf16",
            storage_offset=lambda: 0,
            numel=lambda: 16,
            element_size=lambda: 2,
        )
        config = NS(
            num_blocks=8,
            kv_cache_tensors=[
                NS(size=128, layers=["layer"], layer_stride=128, block_stride=16, offset=0, host_resident=False)
            ],
            kv_cache_groups=[
                NS(layer_names=["layer"], kv_cache_spec=NS(page_size_bytes=16, block_size=128), host_resident=False)
            ],
            kv_cache_layout="test",
        )
        runner = NS(
            draft_tokens_handler=NS(),
            req_states=NS(req_id_to_index={}),
            speculator=NS(adaptive_budget=None, budget=24),
            kv_cache_config=config,
            kv_caches=[cache, cache],
            vllm_config=NS(cache_config=NS(gpu_memory_utilization=0.85, num_gpu_blocks_override=None)),
        )
        worker = NS(model_runner=runner, rank=0)
        result = namespace["read_cache_geometry"](worker)
        self.assertEqual(result["actual_unique_storage_bytes"], 128)
        self.assertEqual(len(result["actual_cache_views"]), 2)
        runner.req_states.req_id_to_index["live"] = 0
        with self.assertRaises(RuntimeError):
            namespace["read_cache_geometry"](worker)


class HistoryGateTests(unittest.TestCase):
    def setUp(self):
        base, _ = history_class()
        ns = dict(RequestLocalHistory=base, replace=replace)
        definitions(TREE / "history_selector15.py", {"RequestLocalHistory15"}, ns)
        definitions(TREE / "history_gate15.py", {"GatedHistory15", "may_copy"}, ns)
        self.gate = ns["GatedHistory15"](8, "npu:0")
        self.may_copy = ns["may_copy"]

    def test_prompt_gate(self):
        self.assertFalse(self.may_copy([1] * 127))
        self.assertFalse(self.may_copy(list(range(2047))))
        self.assertFalse(self.may_copy(list(range(128)) + list(range(9))))
        self.assertTrue(self.may_copy(list(range(128)) + list(range(10))))

    def test_private_index_does_not_change_positions(self):
        g = self.gate
        g.expansion = lambda ids: ids + [17, 16]
        prompt = [3, 5] * 100
        with patch.object(g.last_positions[2], "fill_") as marker:
            g.on_admitted("first", 2, prompt)
            marker.assert_called_once_with(199)
            self.assertEqual(g.index_expansions, 1)
            self.assertEqual(prompt, [3, 5] * 100)
            g.on_removed("first")
            g.on_admitted("second", 2, [1])
            marker.assert_called_with(-2)
            self.assertEqual(g.index_expansions, 1)
            self.assertEqual(g.owners["second"], (2, 2))

    def test_added_token_positions_in_private_index(self):
        cls = runpy.run_path(str(TREE / "history_expansion.py"))["PromptExpansion"]
        expand = cls.__new__(cls)
        expand._added_ids = frozenset({99, 100})
        before = NS(ids=[99, 3, 99], offsets=[(0, 2), (2, 6), (6, 8)])
        edits = [NS(start=lambda: 3, end=lambda: 5)]
        after = NS(ids=[99, 1, 2, 99], offsets=[(0, 2), (2, 4), (4, 9), (9, 11)])
        self.assertTrue(expand._preserves_added(before, after, edits, 3))
        self.assertFalse(expand._preserves_added(before, after, edits, 4))
        self.assertFalse(expand._preserves_added(before, before, [NS(start=lambda: 1, end=lambda: 2)], 0))
        after.ids[-1] = 100
        self.assertFalse(expand._preserves_added(before, after, edits, 3))
        after.ids[-1] = 1
        self.assertFalse(expand._preserves_added(before, after, edits, 3))
        after.ids[1] = 99
        self.assertFalse(expand._preserves_added(before, after, edits, 3))

    def test_unicode_added_tokens(self):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers

        # A real, local byte tokenizer exercises offsets without a checkpoint.
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        tok = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_tokens(["<|marker|>"])
        tok.add_special_tokens(["<|stop|>"])
        cls = runpy.run_path(str(TREE / "history_expansion.py"))["PromptExpansion"]
        with patch("tokenizers.Tokenizer", new=NS(from_file=lambda path: tok)):
            expand = cls(".")
        for text, expected in (
            ("前🙂 [a] [ba] a<|marker|> a<|stop|>", "前🙂 [a] [ba] ba<|marker|> ba<|stop|>"),
            ("[marker] [xmarker] <|marker|>", None),
            ("[er] [marker] <|er|>", None),
            ("[stop] [xstop] <|stop|>", None),
            ("[op] [stop] <|op|>", None),
        ):
            with self.subTest(text=text):
                original = tok.encode(text).ids
                result = expand(original.copy())
                self.assertEqual(result, tok.encode(expected).ids if expected else original)

    def test_index_expansion_boundaries(self):
        cls = runpy.run_path(str(TREE / "history_expansion.py"))["PromptExpansion"]
        expand = cls.__new__(cls)
        expand.tokenizer = NS(
            decode=lambda ids, **kw: "".join(map(chr, ids)),
            encode=lambda text, **kw: NS(ids=list(map(ord, text))),
        )

        def expanded(text):
            return "".join(map(chr, expand(list(map(ord, text)))))

        self.assertEqual(expanded("[a] to [new_a]. data(a, a)"), "[a] to [new_a]. data(new_a, new_a)")
        for text in (
            "a a a", "[a] to [a2]. a", "[a] [new_a] a new_a", "[a] [new_a] data",
            "[a] [new_a] " + "a " * 500, "a to new_a. data(a)", "[a] to (new_a) a",
            "a [a] to [new_a] a", " in the body begin in text", " in to begin in ",
        ):
            self.assertEqual(expanded(text), text)
        expand.tokenizer.encode = lambda text, **kw: NS(ids=[3])
        self.assertEqual(expanded("[a] [new_a] a"), "[a] [new_a] a")

    def test_mixed_and_reuse(self):
        g = self.gate
        states = NS(all_token_ids=NS(gpu=object()), prompt_len=NS(gpu=object()))

        def context(names, slots):
            batch = NS(req_ids=names, idx_mapping_np=slots, idx_mapping=object())
            return g.context(batch, states, object(), 16)

        with (
            patch.object(g.tables[2], "copy_") as transfer,
            patch.object(g.last_positions[2], "fill_") as marker,
        ):
            g.on_admitted("short", 2, [1, 2])
            marker.assert_called_once_with(-2)
            transfer.assert_not_called()
            self.assertTrue(context(["short"], [2]).native_only)
            g.on_admitted("long", 5, [7, 8] * 100)
            self.assertFalse(context(["long", "short"], [5, 2]).native_only)
            self.assertEqual((g.mixed_rows, g.mixed_skipped), (2, 1))
            with self.assertRaises(RuntimeError):
                context(["short"], [5])
            g.on_removed("short")
            g.on_admitted("new", 2, [7, 8] * 90)
            transfer.assert_called_once()
            marker.assert_called_with(179)
            self.assertEqual(g.owners["new"], (2, 2))
            self.assertFalse(context(["new"], [2]).native_only)
            g.on_removed("new")
            g.on_removed("long")
            self.assertFalse(g.unindexed or g.owners or g.by_slot)
            self.assertEqual(g.bypassed, 1)

    def test_reject_wrong_profile(self):
        resolve = runpy.run_path(str(TREE / "node_profile.py"))["resolve_node_selector"]
        args = dict(amtb="ON", amtb_node_selector="history_pair15_v1", amtb_profile="fixed_nodes15_v1")
        self.assertEqual(resolve(args), "history_pair15_v1")
        for overrides in (dict(amtb="OFF"), dict(amtb_profile="fixed_nodes24_v1")):
            with self.assertRaises(ValueError):
                resolve({**args, **overrides})


if __name__ == "__main__":
    unittest.main()
