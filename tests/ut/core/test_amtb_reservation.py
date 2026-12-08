# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU stock tests; native Mamba method bodies are loaded without SDK imports."""

from __future__ import annotations

import ast
import copy
import importlib.util
import sys
import unittest
import weakref
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "vllm_ascend/core/amtb_reservation.py"
SPEC = importlib.util.spec_from_file_location("_amtb_reservation_cpu", MODULE_PATH)
reservation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reservation
SPEC.loader.exec_module(reservation)


def _spec_type(name):
    def initialize(self, **values):
        self.__dict__.update(values)

    return type(name, (), {"__init__": initialize})


MambaSpec = _spec_type("MambaSpec")
FullSpec = _spec_type("FullSpec")
SlidingSpec = _spec_type("SlidingSpec")


class Block:
    def __init__(self, block_id, pool):
        self.block_id = block_id
        self.pool = weakref.ref(pool)
        self.ref_cnt = 0
        self.is_null = block_id == 0


class Pool:
    enable_caching = False

    def __init__(self, size=2025):
        self.num_gpu_blocks = size
        self.blocks = [Block(i, self) for i in range(size)]
        self.available = list(reversed(self.blocks[1:]))

    def get_num_free_blocks(self):
        return len(self.available)

    def get_new_blocks(self, count):
        if count > len(self.available):
            raise RuntimeError("out of stock")
        result = [self.available.pop() for _ in range(count)]
        for block in result:
            assert block.ref_cnt == 0
            block.ref_cnt = 1
        return result

    def free_blocks(self, blocks):
        for block in blocks:
            assert block.ref_cnt == 1
            block.ref_cnt = 0
            self.available.append(block)


class Lifecycle:
    def pop_blocks_for_free(self, request_id):
        self.num_cached_block.pop(request_id, None)
        return self.req_to_blocks.pop(request_id, [])

    def free(self, request_id):
        self.block_pool.free_blocks(self.pop_blocks_for_free(request_id))

    def remove_skipped_blocks(self, *args, **kwargs):
        return None

    def get_num_skipped_tokens(self, computed):
        return 0

    def get_num_blocks_to_allocate(self, request_id, num_tokens, *args, **kwargs):
        return max(
            (num_tokens + self.block_size - 1) // self.block_size - len(self.req_to_blocks.get(request_id, ())), 0
        )

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        count = self.get_num_blocks_to_allocate(request_id, num_tokens)
        blocks = self.block_pool.get_new_blocks(count)
        self.req_to_blocks[request_id].extend(blocks)
        return blocks


def native_mamba_class():
    """Execute real method ASTs with CPU stock types, not mocked formulae.

    vLLM and vllm-ascend package initializers are never imported. Only selected
    method bodies and their MRO are compiled; model/device/transport remain
    outside this test. An installed/source vLLM package must be discoverable.
    """
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("A vLLM source package is required for native formula tests")
    vllm = Path(next(iter(spec.submodule_search_locations)))
    source_path = vllm / "v1/core/single_type_kv_cache_manager.py"
    native = ast.parse(source_path.read_text())
    ascend_path = ROOT / "vllm_ascend/patch/platform/patch_mamba_manager.py"
    ascend = ast.parse(ascend_path.read_text())

    def extract(tree, name, names, base):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        selected = [copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assert {n.name for n in selected} == set(names)
        return ast.ClassDef(
            name=name, bases=[ast.Name(id=base, ctx=ast.Load())], keywords=[], body=selected, decorator_list=[]
        )

    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes.append(
        extract(
            native,
            "SingleTypeKVCacheManager",
            (
                "_get_num_evictable_blocks",
                "_has_partial_local_hit",
                "get_num_blocks_to_allocate",
                "allocate_new_blocks",
            ),
            "Lifecycle",
        )
    )
    nodes.append(
        extract(
            native, "MambaManager", ("get_num_blocks_to_allocate", "allocate_new_blocks"), "SingleTypeKVCacheManager"
        )
    )
    nodes.append(extract(ascend, "AscendMambaManager", ("get_num_blocks_to_allocate",), "MambaManager"))
    namespace = {"Lifecycle": Lifecycle, "MambaSpec": MambaSpec, "cdiv": lambda x, y: (x + y - 1) // y}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(source_path) + ":CPU_native_method_bodies",
            "exec",
        ),
        namespace,
    )
    return namespace["AscendMambaManager"]


class FullManager(Lifecycle):
    pass


class SlidingManager(Lifecycle):
    pass


class Coordinator:
    def __init__(self, managers, pool):
        self.single_type_managers, self.block_pool = managers, pool

    def free(self, request_id):
        for manager in self.single_type_managers:
            manager.free(request_id)

    def pop_blocks_for_free(self, request_id):
        return [block for manager in self.single_type_managers for block in manager.pop_blocks_for_free(request_id)]

    def remove_skipped_blocks(self, *args, **kwargs):
        return None


class Tokens(list):
    pass


class Request:
    def __init__(self, request_id):
        self.request_id = request_id
        self.prompt_token_ids = Tokens(range(16))
        self.num_prompt_tokens = len(self.prompt_token_ids)
        self.num_computed_tokens = 0
        self.sampling_params = SimpleNamespace(max_tokens=64)
        self.spec_token_ids = []


class NativeKV:
    enable_caching = False
    use_eagle = False
    max_model_len = 2048

    def __init__(self, managers, pool):
        self.coordinator, self.block_pool = Coordinator(managers, pool), pool
        self.empty_kv_cache_blocks = SimpleNamespace(blocks=tuple([] for _ in managers))
        self.calls = 0
        self.mode = None
        self.seen = []

    def allocate_slots(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        delay_cache_blocks=False,
        num_encoder_tokens=0,
        skip_zeroing_group_ids=(),
    ):
        self.calls += 1
        managers = self.coordinator.single_type_managers
        counts = tuple(m.num_speculative_blocks for m in managers[:10])
        self.seen.append(counts)
        num_tokens = min(request.num_computed_tokens + num_new_tokens + num_lookahead_tokens, self.max_model_len)
        predictions = [
            m.get_num_blocks_to_allocate(
                request.request_id, num_tokens, [], request.num_computed_tokens, request.num_computed_tokens, num_tokens
            )
            for m in managers
        ]
        if self.mode == "raise":
            raise RuntimeError("native prediction failure")
        if self.mode == "none" or sum(predictions) > self.block_pool.get_num_free_blocks():
            return None
        for index, manager in enumerate(managers):
            manager.allocate_new_blocks(request.request_id, num_tokens, num_tokens)
            manager.num_cached_block[request.request_id] = 0
            if self.mode == "partial_raise" and index == 0:
                raise RuntimeError("failure after one native allocation")
        return object()

    def free(self, request):
        self.coordinator.free(request.request_id)

    def remove_skipped_blocks(self, *args, **kwargs):
        return None


def fixture(mamba, pool_size=2025, *, continuous=False):
    pool = Pool(pool_size)
    managers = []
    for index in range(15):
        if index < 10:
            manager = mamba()
            spec = MambaSpec(
                block_size=2048,
                mamba_cache_mode="none",
                num_speculative_blocks=48,
                num_prefill_checkpoint_blocks=0,
                is_draft=False,
                mamba_type=SimpleNamespace(name="GDN_ATTN"),
            )
            manager.num_speculative_blocks, manager.mamba_cache_mode = 48, "none"
            manager.cached_blocks_this_step = set()
        elif index < 14:
            manager = FullManager()
            spec = FullSpec(
                block_size=896, is_draft=False, sliding_window=None, attention_chunk_size=None, non_causal=False
            )
        else:
            manager = SlidingManager()
            spec = SlidingSpec(block_size=896, is_draft=True, sliding_window=2048, extra_retained_tokens=0)
        manager.kv_cache_spec, manager.block_size = spec, spec.block_size
        manager.block_pool, manager.kv_cache_group_id, manager.enable_caching = pool, index, False
        manager.req_to_blocks, manager.num_cached_block = defaultdict(list), {}
        manager.max_admission_blocks_per_request = None
        manager._partial_hit_reqs, manager.new_block_ids, manager._record_new_block_ids = {}, [], False
        managers.append(manager)
    kv = NativeKV(tuple(managers), pool)
    types = reservation._NativeTypes(
        NativeKV,
        Coordinator,
        Pool,
        Block,
        mamba,
        FullManager,
        SlidingManager,
        MambaSpec,
        FullSpec,
        SlidingSpec,
        Request,
        Tokens,
    )
    with patch.object(reservation, "_native_types", return_value=types):
        helper = (
            reservation.AdaptiveTreeReservation(kv, continuous=True)
            if continuous
            else reservation.AdaptiveTreeReservation(kv)
        )
    return kv, helper, [Request(str(i)) for i in range(8)]


class TestAdaptiveTreeReservation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mamba = native_mamba_class()

    def make(self):
        return fixture(self.mamba)

    def test_continuous_history_survives_reclaim_and_records_regrowth_without_another_transition(self):
        protocol_spec = importlib.util.spec_from_file_location(
            "_reclaim_protocol_stock_cpu", ROOT / "vllm_ascend/worker/v2/spec_decode/tree/reclaim_protocol.py"
        )
        protocol = importlib.util.module_from_spec(protocol_spec)
        protocol_spec.loader.exec_module(protocol)
        for peak, regrowth in ((24, 32), (48, 48)):
            with self.subTest(peak=peak, regrowth=regrowth):
                kv, helper, requests = fixture(self.mamba, pool_size=2176, continuous=True)
                request = requests[0]
                helper.allocate_slots(request, request.num_prompt_tokens, new_computed_blocks=kv.empty_kv_cache_blocks)
                request.num_computed_tokens = request.num_prompt_tokens
                request.spec_token_ids = list(range(peak))
                helper.observe_publications([request])
                helper.allocate_slots(request, peak + 1)
                self.assertEqual(
                    [len(manager.req_to_blocks[request.request_id]) for manager in helper._gdn], [peak + 1] * 10
                )
                request.spec_token_ids = list(range(15))
                helper.observe_publications([request])
                host = protocol.HostReclaimProtocol.__new__(protocol.HostReclaimProtocol)
                host.helper = helper
                plan = dict(
                    request_id=request.request_id,
                    old_tables=[
                        [block.block_id for block in manager.req_to_blocks[request.request_id]]
                        for manager in helper._managers
                    ],
                )
                helper._ledger()
                before = dict(helper._last_stock)
                self.assertEqual(len(host.trim_native(plan)), 10 * (peak - 15))
                helper._ledger()
                self.assertEqual(helper._last_stock["F"] - before["F"], 10 * (peak - 15))
                self.assertEqual(before["P"] - helper._last_stock["P"], 10 * (peak - 15))
                self.assertEqual([len(manager.req_to_blocks[request.request_id]) for manager in helper._gdn], [16] * 10)
                receipt = helper.receipt()
                self.assertEqual(receipt["current_retained"], {request.request_id: 15})
                self.assertEqual(receipt["historical_successful_peak"], {request.request_id: peak})
                request.spec_token_ids = list(range(regrowth))
                helper.observe_publications([request])
                helper.allocate_slots(request, regrowth + 1)
                self.assertEqual(
                    [len(manager.req_to_blocks[request.request_id]) for manager in helper._gdn], [regrowth + 1] * 10
                )
                receipt = helper.receipt()
                self.assertEqual(receipt["current_retained"], {request.request_id: regrowth})
                self.assertEqual(receipt["historical_successful_peak"], {request.request_id: regrowth})
                kv.free(request)
                helper.on_request_finished(request.request_id)
                self.assertEqual(helper.receipt()["historical_successful_peak"], {})

    def admit(self, kv, helper, requests):
        helper.begin_cohort("batch", [r.request_id for r in requests])
        for request in requests:
            helper.allocate_slots(request, len(request.prompt_token_ids), new_computed_blocks=kv.empty_kv_cache_blocks)
            request.num_computed_tokens = request.num_prompt_tokens

    def retire(self, kv, helper, requests):
        for request in requests:
            kv.free(request)
            helper.on_request_finished(request.request_id)

    def test_default_is_not_installed_and_declaration_is_required(self):
        kv, helper, requests = self.make()
        self.assertIs(kv.allocate_slots.__func__, NativeKV.allocate_slots)
        self.assertEqual(kv.calls, 0)
        self.assertTrue(all(m.num_speculative_blocks == 48 for m in helper._gdn))
        with self.assertRaisesRegex(reservation.ReservationError, "explicit finite cohort"):
            helper.allocate_slots(requests[0], 16)
        self.assertEqual(kv.calls, 0)

    def test_successful_peak_growth_and_return_to_narrow_keeps_pages(self):
        kv, helper, requests = self.make()
        self.admit(kv, helper, requests)
        request = requests[-1]
        request.spec_token_ids = list(range(15))
        helper.allocate_slots(request, 16)
        self.retire(kv, helper, requests[:4])
        request.spec_token_ids = list(range(32))
        helper.allocate_slots(request, 33)
        self.assertEqual(helper.receipt()["wide_owners"], ["4", "5", "6", "7"])
        request.spec_token_ids = list(range(15))
        helper.allocate_slots(request, 16)
        self.assertEqual(helper.receipt()["peak"][request.request_id], 32)
        self.assertTrue(all(len(m.req_to_blocks[request.request_id]) == 33 for m in helper._gdn))
        self.assertEqual(kv.seen[-1], (32,) * 10)
        self.assertEqual(helper.receipt()["pending"], {})
        self.assertTrue(all(m.num_speculative_blocks == 48 for m in helper._gdn))
        self.retire(kv, helper, requests[4:])
        self.assertEqual(helper.receipt()["completed_cohorts"], 1)
        self.assertEqual(helper.receipt()["peak"], {})
        self.assertEqual(kv.block_pool.get_num_free_blocks(), 2024)
        self.assertEqual(
            helper.last_cohort_receipt,
            {
                "cohort_id": "batch",
                "B": 2025,
                "F": 2024,
                "P": 0,
                "owners_closed": True,
                "minimum_blocks": 2025,
                "peak_hist": {"0": 7, "32": 1},
                "ever_wide_count": 1,
                "failed": None,
            },
        )
        helper.begin_cohort("next", ["new" + str(i) for i in range(8)])

    def test_explicit_own_instance_dispatch_calls_saved_native_once(self):
        kv, helper, requests = self.make()
        kv.allocate_slots = helper.allocate_slots
        helper.begin_cohort("batch", [r.request_id for r in requests])
        result = kv.allocate_slots(requests[0], 16)
        self.assertIsNotNone(result)
        self.assertEqual(kv.calls, 1)
        self.assertIs(helper._native_allocate.__func__, NativeKV.allocate_slots)
        self.assertEqual(helper.receipt()["peak"], {"0": 0})

    def test_close_unbinds_only_after_actual_idle_without_mode_switch(self):
        kv, helper, requests = self.make()
        kv.allocate_slots = helper.allocate_slots
        self.assertIsNone(helper.active_cohort)
        self.admit(kv, helper, requests)
        self.assertEqual(helper.active_cohort, "batch")
        with self.assertRaisesRegex(reservation.ReservationError, "active finite cohort"):
            helper.close()
        self.retire(kv, helper, requests)
        helper.close()
        self.assertNotIn("allocate_slots", vars(kv))
        self.assertIs(kv.allocate_slots.__func__, NativeKV.allocate_slots)
        self.assertTrue(helper.receipt()["closed"])
        with self.assertRaises(reservation.ReservationError):
            helper.begin_cohort("next", [str(i) for i in range(8)])

    def test_first_growth_checks_all_live_owners_before_mutation(self):
        kv, helper, requests = self.make()
        self.admit(kv, helper, requests)
        self.retire(kv, helper, requests[:3])
        before = kv.calls
        requests[-1].spec_token_ids = list(range(32))
        with self.assertRaisesRegex(reservation.ReservationError, "at most four"):
            helper.allocate_slots(requests[-1], 33)
        self.assertEqual(kv.calls, before)
        self.assertEqual(helper.receipt()["peak"]["7"], 0)

    def test_native_exception_and_none_restore_every_manager_without_peak_commit(self):
        for mode in ("raise", "none"):
            with self.subTest(mode=mode):
                kv, helper, requests = self.make()
                self.admit(kv, helper, requests)
                requests[0].spec_token_ids = list(range(15))
                kv.mode = mode
                before = kv.calls
                with self.assertRaises(RuntimeError):
                    helper.allocate_slots(requests[0], 16)
                self.assertEqual(kv.calls, before + 1)
                self.assertEqual(helper.receipt()["peak"]["0"], 0)
                self.assertEqual(helper.receipt()["pending"], {})
                self.assertTrue(all(m.num_speculative_blocks == 48 for m in helper._gdn))
                with self.assertRaisesRegex(reservation.ReservationError, "previously failed"):
                    helper.allocate_slots(requests[0], 16)

    def test_ambiguous_padding_or_wrong_published_budget_never_calls_native(self):
        for budget in (None, 16, 24, 48):
            with self.subTest(budget=budget):
                kv, helper, requests = self.make()
                self.admit(kv, helper, requests)
                request = requests[0]
                request.spec_token_ids = [] if budget is None else list(range(budget))
                before = kv.calls
                with self.assertRaisesRegex(reservation.ReservationError, "0/15/32"):
                    helper.allocate_slots(request, 16)
                self.assertEqual(kv.calls, before)

    def test_partial_native_failure_is_not_rolled_back_or_retried(self):
        kv, helper, requests = self.make()
        self.admit(kv, helper, requests)
        request = requests[0]
        request.spec_token_ids = list(range(15))
        kv.mode = "partial_raise"
        before = kv.calls
        with self.assertRaisesRegex(RuntimeError, "after one native allocation"):
            helper.allocate_slots(request, 16)
        self.assertEqual(kv.calls, before + 1)
        self.assertEqual(len(helper._gdn[0].req_to_blocks["0"]), 16)
        self.assertEqual(len(helper._gdn[1].req_to_blocks["0"]), 1)
        self.assertEqual(helper.receipt()["peak"]["0"], 0)
        self.assertEqual(helper.receipt()["pending"], {})
        self.assertTrue(all(m.num_speculative_blocks == 48 for m in helper._gdn))
        with self.assertRaisesRegex(reservation.ReservationError, "previously failed"):
            helper.allocate_slots(request, 16)

    def test_wide_certificate_cannot_admit_a_retired_owner(self):
        kv, helper, requests = self.make()
        self.admit(kv, helper, requests)
        self.retire(kv, helper, requests[:4])
        requests[-1].spec_token_ids = list(range(32))
        helper.allocate_slots(requests[-1], 33)
        for manager in helper._managers:
            manager.req_to_blocks["0"] = kv.block_pool.get_new_blocks(1)
        requests[-1].spec_token_ids = list(range(15))
        before = kv.calls
        with self.assertRaisesRegex(reservation.ReservationError, "reentered"):
            helper.allocate_slots(requests[-1], 16)
        self.assertEqual(kv.calls, before)

    def test_first_growth_rejects_noncanonical_shared_or_aliased_blocks(self):
        for corruption in ("shared", "alias", "foreign"):
            with self.subTest(corruption=corruption):
                kv, helper, requests = self.make()
                self.admit(kv, helper, requests)
                self.retire(kv, helper, requests[:4])
                blocks = helper._gdn[0].req_to_blocks["7"]
                if corruption == "shared":
                    blocks[0].ref_cnt = 2
                elif corruption == "alias":
                    helper._gdn[1].req_to_blocks["7"][0] = blocks[0]
                else:
                    foreign = Block(blocks[0].block_id, kv.block_pool)
                    foreign.ref_cnt = 1
                    blocks[0] = foreign
                requests[-1].spec_token_ids = list(range(32))
                before = kv.calls
                with self.assertRaisesRegex(reservation.ReservationError, "noncanonical"):
                    helper.allocate_slots(requests[-1], 33)
                self.assertEqual(kv.calls, before)

    def test_all_fifteen_owner_sets_and_stable_hooks_are_required(self):
        for changed in ("owners", "hook"):
            with self.subTest(changed=changed):
                kv, helper, requests = self.make()
                self.admit(kv, helper, requests)
                if changed == "owners":
                    helper._managers[-1].req_to_blocks["alien"] = []
                else:
                    helper._gdn[0].allocate_new_blocks = lambda *a, **kw: []
                requests[0].spec_token_ids = list(range(15))
                before = kv.calls
                with self.assertRaises(reservation.ReservationError):
                    helper.allocate_slots(requests[0], 16)
                self.assertEqual(kv.calls, before)

    def test_pop_is_not_free_and_end_cannot_hide_unowned_stock(self):
        kv, helper, requests = self.make()
        self.admit(kv, helper, requests)
        popped = kv.coordinator.pop_blocks_for_free("0")
        with self.assertRaisesRegex(reservation.ReservationError, "stock does not close"):
            helper.on_request_finished("0")
        self.assertNotIn("0", helper.receipt()["finished"])
        kv.block_pool.free_blocks(popped)
        helper.on_request_finished("0")
        self.retire(kv, helper, requests[1:])
        self.assertIsNone(helper.receipt()["cohort"])

    def test_unreturned_idle_stock_and_small_pool_are_rejected(self):
        with self.assertRaisesRegex(reservation.ReservationError, "below 2025"):
            fixture(self.mamba, 2024)
        kv, helper, _ = self.make()
        kv.block_pool.get_new_blocks(1)
        with self.assertRaisesRegex(reservation.ReservationError, "stock does not close"):
            helper.begin_cohort("x", [str(i) for i in range(8)])

    def test_no_join_reentry_or_early_retirement_before_complete_admission(self):
        kv, helper, requests = self.make()
        helper.begin_cohort("batch", [r.request_id for r in requests])
        helper.allocate_slots(requests[0], 16)
        kv.free(requests[0])
        helper.on_request_finished("0")
        with self.assertRaisesRegex(reservation.ReservationError, "early retirement"):
            helper.allocate_slots(requests[1], 16)

    def test_explicit_ids_and_remote_prefix_arguments_are_not_inferred(self):
        for ids in (["x"] * 8, [str(i) for i in range(7)], "abcdefgh"):
            kv, helper, requests = self.make()
            with self.assertRaises(reservation.ReservationError):
                helper.begin_cohort("bad", ids)
        kv, helper, requests = self.make()
        helper.begin_cohort("batch", [r.request_id for r in requests])
        with self.assertRaisesRegex(reservation.ReservationError, "remote"):
            helper.allocate_slots(requests[0], 16, num_external_computed_tokens=1)
        self.assertEqual(kv.calls, 0)

    def test_native_ascend_and_core_formulae_match_per_method_scope(self):
        """The former per-method override and full synchronous scope agree."""
        old_kv, _, _ = self.make()
        new_kv, _, _ = self.make()
        old, new = old_kv.coordinator.single_type_managers[0], new_kv.coordinator.single_type_managers[0]
        peak = 0
        for published in (0, 15, 32, 15):
            effective = max(peak, published)
            arguments = ("one", 128, [], 16, 16, 128)
            old.num_speculative_blocks = effective
            old_prediction = old.get_num_blocks_to_allocate(*arguments)
            old.num_speculative_blocks = 48
            old.num_speculative_blocks = effective
            old.allocate_new_blocks("one", 128, 128)
            old.num_speculative_blocks = 48
            new.num_speculative_blocks = effective
            new_prediction = new.get_num_blocks_to_allocate(*arguments)
            new.allocate_new_blocks("one", 128, 128)
            new.num_speculative_blocks = 48
            self.assertEqual(old_prediction, new_prediction)
            self.assertEqual(
                [b.block_id for b in old.req_to_blocks["one"]], [b.block_id for b in new.req_to_blocks["one"]]
            )
            self.assertEqual(len(new.req_to_blocks["one"]), effective + 1)
            peak = effective


if __name__ == "__main__":
    unittest.main()
