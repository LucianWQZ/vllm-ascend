# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import copy
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "_native_adaptive_budget_cpu", _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/adaptive_budget.py"
)
_BUDGET = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _BUDGET
_SPEC.loader.exec_module(_BUDGET)
AdaptiveTreeBudget, select_budget = _BUDGET.AdaptiveTreeBudget, _BUDGET.select_budget
_CAP_SPEC = importlib.util.spec_from_file_location(
    "_native_tree_backend_cpu", _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/calibration_profile.py"
)
_CAPABILITIES = importlib.util.module_from_spec(_CAP_SPEC)
sys.modules[_CAP_SPEC.name] = _CAPABILITIES
_CAP_SPEC.loader.exec_module(_CAPABILITIES)


def batch(mapping, *, prefill=False, tokens=None):
    rows = len(mapping)
    return SimpleNamespace(
        num_reqs=rows,
        req_ids=list(mapping),
        idx_mapping_np=list(mapping.values()),
        has_prefill=prefill,
        has_structured_output_reqs=False,
        num_tokens=tokens if tokens is not None else rows * 16,
        num_tokens_after_padding=tokens if tokens is not None else rows * 16,
        num_reqs_after_padding=rows,
    )


class TestAdaptiveTreeBudget(unittest.TestCase):
    def publish(self, controller, current, residents, *, skipped=False):
        decision = controller.begin(current, residents, set(), set())
        if not skipped:
            self.assertEqual(controller.mark_built(current.num_reqs, 48), decision.budget)
        controller.complete()
        publication = controller.publish(current, residents, skipped=skipped)
        self.assertEqual(publication.generation, decision.generation)
        return publication

    def admitted(self):
        controller = AdaptiveTreeBudget()
        residents = {}
        for slot in range(8):
            req_id = f"request-{slot}"
            residents[req_id] = slot
            decision = self.publish(controller, batch({req_id: slot}, prefill=True), residents)
            self.assertEqual(decision.budget, 15)
        return controller, residents

    def test_table_and_invalid_signals(self):
        for rows, prefill, expected in (
            (None, None, 15),
            (0, False, 15),
            (1, None, 15),
            (1, True, 15),
            (1, False, 32),
            (4, False, 32),
            (5, False, 15),
            (8, False, 15),
        ):
            with self.subTest(rows=rows, prefill=prefill):
                self.assertEqual(select_budget(rows, prefill), expected)
        for rows, prefill in ((False, False), (-1, False), (9, False), (1.0, False), (1, 0)):
            with self.subTest(rows=rows, prefill=prefill), self.assertRaises(ValueError):
                select_budget(rows, prefill)
        with self.assertRaises(ValueError):
            AdaptiveTreeBudget("unknown")

    def test_narrow_wide_new_cohort_resets_with_slot_reuse(self):
        controller, residents = self.admitted()
        self.assertEqual(self.publish(controller, batch(residents), residents).budget, 15)
        tail = dict(list(residents.items())[4:])
        self.assertEqual(self.publish(controller, batch(tail), tail).budget, 32)
        last = dict(list(tail.items())[-1:])
        self.assertEqual(self.publish(controller, batch(last), last).budget, 32)
        replacement = {"next-request": 0}
        self.assertEqual(self.publish(controller, batch(replacement, prefill=True), replacement).budget, 15)
        self.assertEqual(controller.cohort_index, 1)
        self.assertEqual(controller.wide_owners, set())
        self.assertEqual(controller.histogram["4/32"], 1)

    def test_subset_decode_is_rejected_and_latched(self):
        controller, residents = self.admitted()
        current = batch(dict(list(residents.items())[:4]))
        with self.assertRaisesRegex(RuntimeError, "entire resident"):
            controller.begin(current, residents, set(), set())
        with self.assertRaisesRegex(RuntimeError, "restart"):
            controller.begin(batch(residents), residents, set(), set())

    def test_join_and_retained_old_publication_are_rejected(self):
        controller, residents = self.admitted()
        self.publish(controller, batch(residents), residents)
        tail = dict(list(residents.items())[-1:])
        self.publish(controller, batch(tail), tail)
        replacement = batch({"next": 0}, prefill=True)
        with self.assertRaisesRegex(RuntimeError, "retirement"):
            controller.begin(replacement, {"next": 0}, set(), {"request-7"})

    def test_publication_requires_same_batch_and_slots(self):
        for mutate in ("batch", "slots", "mapping"):
            with self.subTest(mutate=mutate):
                controller, residents = self.admitted()
                current = batch(residents)
                controller.begin(current, residents, set(), set())
                controller.mark_built(8, 48)
                controller.complete()
                if mutate == "batch":
                    current = batch(residents)
                elif mutate == "slots":
                    current.idx_mapping_np.reverse()
                else:
                    residents["request-0"] = 9
                with self.assertRaises(RuntimeError):
                    controller.publish(current, residents, skipped=False)

    def test_skipped_proposal_publishes_zero_once(self):
        controller, residents = self.admitted()
        current = batch(residents)
        publication = self.publish(controller, current, residents, skipped=True)
        self.assertEqual(publication.budget, 0)
        with self.assertRaises(RuntimeError):
            controller.publish(current, residents, skipped=True)

    def test_capacity_pending_and_failed_build_cannot_be_reused(self):
        controller = AdaptiveTreeBudget()
        current = batch({"first": 0}, prefill=True)
        with self.assertRaisesRegex(RuntimeError, "pending"):
            controller.begin(current, {"first": 0}, {"previous"}, set())
        controller = AdaptiveTreeBudget()
        controller.begin(current, {"first": 0}, set(), set())
        with self.assertRaisesRegex(RuntimeError, "storage"):
            controller.mark_built(1, 32)
        controller.abort()
        with self.assertRaisesRegex(RuntimeError, "restart"):
            controller.begin(current, {"first": 0}, set(), set())


# These tests execute the production Python methods unchanged. SDK operations
# and the upstream device forward are stubs; no numerical kernel correctness or
# device qualification is inferred from these host call-chain checks.
def _selected_class(path, name, methods=None):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    node = copy.deepcopy(node)
    node.decorator_list = []
    if methods is not None:
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        if {n.name for n in node.body} != set(methods):
            raise RuntimeError(f"Missing actual methods in {path}")
    return node


def _exec_ast(nodes, path, namespace):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(path), "exec"),
        namespace,
    )


class _MetadataTensor:
    def __init__(self, shape, dtype="float32", device=None):
        self.shape, self.dtype = tuple(shape), dtype
        self.device = device or SimpleNamespace(type="npu")
        self.ndim = len(self.shape)

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def float(self):
        return _MetadataTensor(self.shape, "float32", self.device)

    def __add__(self, other):
        return self

    def unsqueeze(self, dim):
        return _MetadataTensor((*self.shape[:dim], 1, *self.shape[dim:]), self.dtype, self.device)

    def flatten(self, start, end):
        return _MetadataTensor(
            (*self.shape[:start], math.prod(self.shape[start : end + 1]), *self.shape[end + 1 :]),
            self.dtype,
            self.device,
        )

    def view(self, *shape):
        if shape == ("int8",):
            return _MetadataTensor(self.shape, "int8", self.device)
        shape = list(shape)
        if -1 in shape:
            shape[shape.index(-1)] = math.prod(self.shape) // -math.prod(shape)
        return _MetadataTensor(shape, self.dtype, self.device)

    def stride(self, dim):
        return math.prod(self.shape[dim + 1 :])

    def data_ptr(self):
        return id(self)

    def __getitem__(self, indices):
        if not isinstance(indices, tuple):
            indices = (indices,)
        result = []
        for dim, size in enumerate(self.shape):
            index = indices[dim] if dim < len(indices) else slice(None)
            if isinstance(index, slice):
                result.append(len(range(*index.indices(size))))
            elif not isinstance(index, int):
                result.append(len(index))
        return _MetadataTensor(result, self.dtype, self.device)


class _KernelLaunch:
    def __init__(self):
        self.calls = []
        self.error = None

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            if self.error is not None:
                raise self.error

        return launch


class _DraftIds:
    def __init__(self, req_ids, draft_token_ids):
        self.req_ids, self.draft_token_ids = req_ids, draft_token_ids


def _production_chain(mode="ON", profile="finite8_15_32_v1", fixed_budget=15):
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("A discoverable vLLM source dependency is required")
    vllm = Path(next(iter(spec.submodule_search_locations)))
    torch = ModuleType("torch")
    for dtype in ("bfloat16", "float32", "int8", "int32", "int64", "bool"):
        setattr(torch, dtype, dtype)
    torch.empty = torch.zeros = lambda *shape, dtype="float32", device=None: _MetadataTensor(
        shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape, dtype, device
    )
    torch.full = lambda shape, value, dtype, device: _MetadataTensor(shape, dtype, device)
    torch.log_softmax = lambda tensor, **kwargs: tensor
    torch.topk = lambda tensor, k, **kwargs: (tensor, _MetadataTensor(tensor.shape, "int64", tensor.device))
    kernel = _KernelLaunch()
    op_path = _ROOT / "vllm_ascend/ops/triton/spec_decode/tree/adaptive_tree.py"
    op_tree = ast.parse(op_path.read_text())
    op = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree")
    op.__dict__.update(
        torch=torch,
        triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        _build_tree_best_first_kernel=kernel,
    )
    _exec_ast(
        [
            copy.deepcopy(n)
            for n in op_tree.body
            if isinstance(n, ast.FunctionDef) and n.name in ("build_tree_from_sorted_child_scores", "_validate_inputs")
        ],
        op_path,
        op.__dict__,
    )
    mega = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.mega_tree")
    mega.build_dflash2_tree = Mock(side_effect=lambda *args: args[-1])
    mega._compute_dflash2_transition_bias = lambda ids, *args: _MetadataTensor((ids.shape[0], 15, 64, 64))
    modules = {op.__name__: op, mega.__name__: mega, "torch": torch}
    namespace = {
        "torch": torch,
        "AdaptiveTreeBudget": AdaptiveTreeBudget,
        "CONTINUOUS_PROFILE": _BUDGET.CONTINUOUS_PROFILE,
        "CONTINUOUS_PROFILES": _BUDGET.CONTINUOUS_PROFILES,
        "CONTINUOUS_C15_PROFILE": _BUDGET.CONTINUOUS_C15_PROFILE,
        "ContinuousTreeBudget": _BUDGET.ContinuousTreeBudget,
        "tree_backend": _CAPABILITIES.tree_backend,
        "logger": Mock(),
        "TreeLayout": lambda **fields: SimpleNamespace(**fields),
        "TreeGraphStats": Mock,
        "TreeShape": lambda depth, budget: SimpleNamespace(draft_depth=depth, draft_node_budget=budget),
    }
    builder_path = _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/mega_tree_builder.py"
    _exec_ast([_selected_class(builder_path, "DFlash2MegaTreeBuilder")], builder_path, namespace)
    cfg = SimpleNamespace(
        amtb=mode,
        amtb_profile=profile if mode == "ON" else None,
        budget=48,
        candidate_size=64,
        amtb_fixed_budget=fixed_budget if profile == "continuous_v2" else None,
    )
    namespace["get_ascend_config"] = lambda: SimpleNamespace(tree_spec_config=cfg)

    class ForwardBoundary:
        def __init__(self, config, device):
            self.use_local_argmax_reduction = False
            self.num_speculative_steps = self.num_query_per_req = 15
            self.max_num_reqs, self.hidden_size, self.dtype = 8, 256, "bfloat16"
            self.draft_tokens = _MetadataTensor((8, 15), "int64", device)
            self.parent_calls = 0
            self.parent_error = None

        def load_model(self, model):
            self.model = model

        def propose(self, current, *args, num_speculative_tokens=None, **kwargs):
            self.parent_calls += 1
            if self.parent_error is not None:
                raise self.parent_error
            if num_speculative_tokens == 0:
                # Actual native DFlash returns persistent storage even for skip0.
                return self.draft_tokens[: current.num_reqs]
            self.tree = self._view_tree_layout(current.num_reqs)
            self.tree_builder.build(
                _MetadataTensor((current.num_reqs, 15, 64), "int64"),
                _MetadataTensor((current.num_reqs, 15, 64)),
                _MetadataTensor((current.num_reqs, 15, 256)),
                _MetadataTensor((current.num_reqs,), "int64"),
                self.tree,
            )
            self._tree_finalized = True
            return _MetadataTensor((current.num_reqs, 15), "int64")

    namespace["AscendDFlashSpeculator"] = ForwardBoundary
    spec_path = _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/speculator.py"
    _exec_ast(
        [
            _selected_class(
                spec_path,
                "AscendDFlash2TreeSpeculator",
                ("__init__", "load_model", "propose", "_build_or_replay_tree", "_view_tree_layout"),
            )
        ],
        spec_path,
        namespace,
    )
    speculator = namespace["AscendDFlash2TreeSpeculator"](SimpleNamespace(), SimpleNamespace(type="npu"))
    selector = SimpleNamespace(
        predecessor_codebook=_MetadataTensor((64, 256), "bfloat16"),
        successor_codebook=_MetadataTensor((64, 256), "bfloat16"),
        hidden_projection=lambda t: t,
    )
    speculator.load_model(SimpleNamespace(model=SimpleNamespace(candidate_selector=selector)))
    utils = vllm / "v1/worker/gpu/spec_decode/utils.py"
    namespace.update(new_d2h_stream=lambda device: None, DraftTokenIds=_DraftIds)
    _exec_ast([_selected_class(utils, "DraftTokensHandler")], utils, namespace)
    handler_path = _ROOT / "vllm_ascend/worker/v2/spec_decode/tree/draft_tokens.py"
    _exec_ast([_selected_class(handler_path, "TreeDraftTokensHandler")], handler_path, namespace)
    states = SimpleNamespace(req_id_to_index={}, draft_tokens=_MetadataTensor((8, 48), "int64"))
    handler = namespace["TreeDraftTokensHandler"](None, states, speculator)
    scheduler_path = vllm / "v1/core/sched/scheduler.py"
    scheduler_node = _selected_class(scheduler_path, "Scheduler", ("update_draft_token_ids",))
    scheduler_node.bases = []
    _exec_ast([scheduler_node], scheduler_path, namespace)
    scheduler = namespace["Scheduler"]()
    scheduler.requests = {}
    scheduler.structured_output_manager = SimpleNamespace(trim_spec_tokens=lambda request, ids: ids)
    runner_path = vllm / "v1/worker/gpu/model_runner.py"
    publish_call = next(
        n
        for n in ast.walk(ast.parse(runner_path.read_text()))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "set_draft_tokens"
    )
    publish = ast.parse("def publish(self, input_batch, draft_tokens, num_spec_tokens):\n    pass").body[0]
    publish.body = [ast.Expr(value=copy.deepcopy(publish_call))]
    _exec_ast([publish], runner_path, namespace)
    return SimpleNamespace(
        speculator=speculator,
        handler=handler,
        states=states,
        kernel=kernel,
        modules=modules,
        mega=mega,
        scheduler=scheduler,
        namespace=namespace,
        torch=torch,
        publish_width=namespace["publish"],
    )


class TestActualAdaptivePublication(unittest.TestCase):
    def test_capacity_nomination_uses_existing_draft_publication_and_does_not_change_tokens(self):
        chain = _production_chain(profile="continuous_v2", fixed_budget=24)
        chain.speculator.tree_config.amtb_live_reclaim = True
        chain.speculator.adaptive_budget.configure_capacity(625)
        residents = {}
        for index in range(3):
            req = f"r{index}"
            residents[req] = index
            self.step(chain, residents, prefill=True, batch_mapping={req: index})
            result = self.consume(chain)
            self.assertFalse(result.draft_capacity_limited)
        self.step(chain, residents)
        result = self.consume(chain)
        self.assertTrue(result.draft_capacity_limited)
        self.assertEqual([len(row) for row in result.draft_token_ids], [15, 15, 15])
        self.assertTrue(all(len(request.spec_token_ids) == 15 for request in chain.scheduler.requests.values()))

    def native_layout(self, rows, capacity):
        return SimpleNamespace(
            tokens=_MetadataTensor((rows, capacity), "int64"),
            depths=_MetadataTensor((rows, capacity), "int32"),
            parents=_MetadataTensor((rows, capacity), "int32"),
            num_nodes=_MetadataTensor((rows,), "int32"),
            visibility=_MetadataTensor((rows, capacity, capacity), "bool"),
            first_child=_MetadataTensor((rows, capacity + 1), "int32"),
            next_sibling=_MetadataTensor((rows, capacity + 1), "int32"),
        )

    def test_native24_and_legacy_capacities_reach_actual_builder_kernel(self):
        for rows in (1, 4, 8):
            for capacity in (15, 24, 32, 48):
                with self.subTest(rows=rows, capacity=capacity):
                    chain = _production_chain("OFF")
                    builder = chain.speculator.tree_builder
                    builder.common_top64 = True
                    layout = self.native_layout(rows, capacity)
                    with patch.dict(sys.modules, chain.modules):
                        result = builder.build(
                            _MetadataTensor((rows, 15, 64), "int64"),
                            _MetadataTensor((rows, 15, 64)),
                            _MetadataTensor((rows, 15, 256)),
                            _MetadataTensor((rows,), "int64"),
                            layout,
                        )
                    self.assertIs(result, layout)
                    self.assertIsNone(builder.adaptive_budget)
                    self.assertEqual(len(chain.kernel.calls), 1)
                    grid, arguments, _ = chain.kernel.calls[0]
                    self.assertEqual(grid, (rows,))
                    self.assertEqual(arguments[10], capacity)  # selection_budget
                    self.assertEqual(arguments[18], capacity)  # physical storage
                    self.assertFalse(arguments[20])  # No logical-to-physical padding.

    def test_on24_in_c48_is_rejected_before_kernel_or_publication(self):
        chain = _production_chain("ON")
        controller = chain.speculator.adaptive_budget
        controller.active = _BUDGET.BudgetDecision(1, 1, ("tail",), (0,), 24)
        layout = self.native_layout(1, 48)
        with patch.dict(sys.modules, chain.modules), self.assertRaisesRegex(ValueError, "Unsupported logical"):
            chain.speculator.tree_builder.build(
                _MetadataTensor((1, 15, 64), "int64"),
                _MetadataTensor((1, 15, 64)),
                _MetadataTensor((1, 15, 256)),
                _MetadataTensor((1,), "int64"),
                layout,
            )
        self.assertEqual(chain.kernel.calls, [])
        self.assertFalse(controller.built)
        self.assertEqual(chain.handler._pending_counts, {})

    def step(self, chain, residents, *, prefill=False, skipped=False, batch_mapping=None):
        chain.states.req_id_to_index = dict(residents)
        current = batch(residents if batch_mapping is None else batch_mapping, prefill=prefill)
        current.tree_acceptance = None
        current.idx_mapping = current.idx_mapping_np
        with patch.dict(sys.modules, chain.modules):
            tokens = chain.speculator.propose(
                current,
                {},
                {},
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                num_speculative_tokens=0 if skipped else 15,
            )
            chain.publish_width(
                SimpleNamespace(draft_tokens_handler=chain.handler), current, tokens, 0 if skipped else 15
            )
        return current, tokens

    def consume(self, chain):
        result = chain.handler.get_draft_tokens()
        for req in result.req_ids:
            chain.scheduler.requests.setdefault(
                req, SimpleNamespace(is_finished=lambda: False, is_prefill_chunk=False, spec_token_ids=[])
            )
        chain.scheduler.update_draft_token_ids(result)
        return result

    def admitted(self):
        chain = _production_chain()
        residents = {}
        for slot in range(8):
            req = f"request-{slot}"
            residents[req] = slot
            chain.states.req_id_to_index = dict(residents)
            current = batch({req: slot}, prefill=True)
            current.tree_acceptance, current.idx_mapping = None, [slot]
            with patch.dict(sys.modules, chain.modules):
                tokens = chain.speculator.propose(current, {}, {}, None, None, None, None, None, None, None, None)
                chain.publish_width(SimpleNamespace(draft_tokens_handler=chain.handler), current, tokens, 15)
            self.consume(chain)
        return chain, residents

    def test_frozen_n_reaches_actual_kernel_wrapper_and_native_scheduler(self):
        chain, residents = self.admitted()
        self.step(chain, residents)
        self.assertEqual({len(row) for row in self.consume(chain).draft_token_ids}, {15})
        self.assertEqual(chain.kernel.calls[-1][1][10], 15)
        tail = dict(list(residents.items())[4:])
        for req in set(residents) - set(tail):
            chain.handler.discard(req)
        _, tokens = self.step(chain, tail)
        publication = self.consume(chain)
        self.assertEqual(tokens.shape, (4, 48))
        self.assertEqual({len(row) for row in publication.draft_token_ids}, {32})
        self.assertEqual({len(chain.scheduler.requests[req].spec_token_ids) for req in tail}, {32})
        self.assertEqual(chain.kernel.calls[-1][1][10], 32)
        self.assertEqual(chain.kernel.calls[-1][1][18], 48)
        self.assertTrue(chain.kernel.calls[-1][1][20])
        self.assertTrue(chain.speculator.adaptive_budget.built is False)

    def test_skip_zero_uses_native_empty_publication_without_reusing_previous_tree(self):
        chain, residents = self.admitted()
        self.step(chain, residents)
        self.consume(chain)
        calls = len(chain.kernel.calls)
        _, tokens = self.step(chain, residents, skipped=True)
        self.assertEqual(tokens.shape[1], 48)  # Parent storage is retained, native publication is sliced to zero.
        self.assertEqual(len(chain.kernel.calls), calls)
        self.assertEqual({len(row) for row in self.consume(chain).draft_token_ids}, {0})
        self.assertTrue(all(not request.spec_token_ids for request in chain.scheduler.requests.values()))

    def test_pending_slot_and_generation_invalidations_fail_closed(self):
        for corruption in ("pending", "slot", "generation"):
            with self.subTest(corruption=corruption):
                chain, residents = self.admitted()
                self.step(chain, residents)
                if corruption == "pending":
                    with self.assertRaisesRegex(RuntimeError, "pending"):
                        self.step(chain, residents)
                else:
                    if corruption == "slot":
                        chain.states.req_id_to_index["request-0"] = 99
                    else:
                        chain.speculator.adaptive_budget.generation += 1
                    with self.assertRaisesRegex(RuntimeError, "consumption"):
                        chain.handler.get_draft_tokens()
                self.assertTrue(chain.speculator.adaptive_budget.failed)

    def test_real_propose_build_failure_latches_and_cannot_retry_native_forward(self):
        chain, residents = self.admitted()
        chain.kernel.error = RuntimeError("device boundary failed")
        with self.assertRaisesRegex(RuntimeError, "device boundary"):
            self.step(chain, residents)
        calls = chain.speculator.parent_calls
        self.assertTrue(chain.speculator.adaptive_budget.failed)
        self.assertIsNone(chain.speculator.adaptive_budget.active)
        with self.assertRaisesRegex(RuntimeError, "restart"):
            self.step(chain, residents)
        self.assertEqual(chain.speculator.parent_calls, calls)

    def test_native_off_constructs_no_controller_and_retains_legacy_handler_route(self):
        chain = _production_chain("OFF")
        self.assertIsNone(chain.speculator.adaptive_budget)
        self.assertFalse(chain.speculator.tree_builder.common_top64)
        _, tokens = self.step(chain, {"native": 0}, prefill=True)
        result = self.consume(chain)
        self.assertEqual(tokens.shape[1], 48)
        self.assertEqual(len(result.draft_token_ids[0]), 48)
        chain.mega.build_dflash2_tree.assert_called_once()
        self.assertEqual(chain.kernel.calls, [])
        self.step(chain, {"native": 0}, skipped=True)
        self.assertEqual(self.consume(chain).draft_token_ids, [[]])

    def test_dummy_build_does_not_need_or_create_a_real_proposal(self):
        # Known blocker: propose disables the controller for dummy runs, but
        # its builder still requires an active real-cohort decision.
        chain = _production_chain()
        current = batch({"dummy": 0}, prefill=True)
        current.tree_acceptance = None
        with patch.dict(sys.modules, chain.modules):
            chain.speculator.propose(current, {}, {}, None, None, None, None, None, None, None, None, dummy_run=True)
        self.assertEqual(chain.speculator.parent_calls, 1)
        self.assertIsNone(chain.speculator.adaptive_budget.active)
        self.assertFalse(chain.speculator.adaptive_budget.failed)

    def test_actual_config_validator_requires_profile_capacity_and_fixed_depth(self):
        chain = _production_chain("OFF")
        path = _ROOT / "vllm_ascend/ascend_config.py"
        namespace = {}
        _exec_ast([_selected_class(path, "TreeSpecConfig", ("validate_runtime",))], path, namespace)
        validate = namespace["TreeSpecConfig"].validate_runtime
        cfg = SimpleNamespace(
            amtb="ON",
            backend="megatree",
            amtb_profile="finite8_15_32_v1",
            budget=48,
            amtb_fixed_budget=None,
            amtb_max_budget=None,
            amtb_calibration_profile=None,
            amtb_live_reclaim=False,
        )
        spec = SimpleNamespace(
            draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
            use_dflash=lambda: True,
            num_speculative_tokens=15,
            enable_adaptive_verification=False,
            uses_dynamic_speculative_decoding=lambda: False,
            prefill_context_kv_only=False,
            draft_decode_context_parallel_size=None,
            enforce_eager=True,
        )
        runtime = SimpleNamespace(
            use_v2_model_runner=True,
            speculative_config=spec,
            model_config=SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"],
                dtype="bfloat16",
                enforce_eager=True,
                max_model_len=2048,
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                tensor_parallel_size=2,
                data_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(async_scheduling=False, enable_chunked_prefill=False, max_num_seqs=8),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            kv_transfer_config=None,
            ec_transfer_config=None,
            lora_config=None,
        )
        with patch.dict(sys.modules, {"torch": chain.torch}):
            validate(cfg, runtime)
            cfg.amtb_live_reclaim = True
            with self.assertRaisesRegex(ValueError, "continuous MegaTree"):
                validate(cfg, runtime)
            cfg.amtb_live_reclaim = False
            previous_profile = cfg.amtb_profile
            cfg.amtb_profile, cfg.amtb_fixed_budget, cfg.amtb_live_reclaim = "continuous_v2", 24, True
            validate(cfg, runtime)
            cfg.amtb_profile, cfg.amtb_fixed_budget, cfg.amtb_live_reclaim = previous_profile, None, False
            for capacity in (15, 24, 32, 48):
                cfg.amtb, cfg.budget = "OFF", capacity
                validate(cfg, runtime)
            cfg.budget = 16
            with self.assertRaisesRegex(ValueError, "C24"):
                validate(cfg, runtime)
            for capacity in (15, 24, 32):
                cfg.amtb, cfg.budget = "ON", capacity
                with self.assertRaisesRegex(ValueError, "C48"):
                    validate(cfg, runtime)
            cfg.budget, cfg.amtb_profile, cfg.amtb_fixed_budget = 48, "continuous_v2", 15
            cfg.amtb_fixed_budget, cfg.amtb_max_budget = 24, 24
            validate(cfg, runtime)
            cfg.amtb_fixed_budget, cfg.amtb_max_budget = 15, None
            for limit in (1, 4, 8):
                runtime.scheduler_config.max_num_seqs = limit
                validate(cfg, runtime)
            for limit in (0, 9, True):
                runtime.scheduler_config.max_num_seqs = limit
                with self.assertRaisesRegex(ValueError, "max_num_seqs"):
                    validate(cfg, runtime)
            cfg.amtb_fixed_budget = None
            with self.assertRaisesRegex(ValueError, "calibrated profile"):
                validate(cfg, runtime)
            cfg.amtb_fixed_budget, cfg.amtb_calibration_profile = 15, {}
            with self.assertRaisesRegex(ValueError, "without a fixed action"):
                validate(cfg, runtime)
            cfg.amtb_calibration_profile, cfg.amtb_fixed_budget = None, None
            cfg.amtb_profile, runtime.scheduler_config.max_num_seqs = "finite8_15_32_v1", 4
            with self.assertRaisesRegex(ValueError, "max_num_seqs"):
                validate(cfg, runtime)
            runtime.scheduler_config.max_num_seqs = 8
            cfg.budget, cfg.amtb_profile = 48, None
            with self.assertRaisesRegex(ValueError, "explicit"):
                validate(cfg, runtime)


class TestPublicTokenRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "_public_tree_benchmark_cpu", _ROOT / "benchmarks/amtb/run_columnmap.py"
        )
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def test_explicit_flat_tokens_preserve_the_user_prompt(self):
        tokens = [248045, 12, 248046]

        def apply(messages, **kwargs):
            self.assertEqual(messages, [{"role": "user", "content": "A user question"}])
            self.assertEqual(
                kwargs,
                dict(tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False),
            )
            # Current tokenizers return a mapping unless explicitly asked for IDs.
            return tokens if kwargs.get("return_dict") is False else {"input_ids": tokens}

        result = self.runner.render(SimpleNamespace(apply_chat_template=apply), {"text": "A user question"})
        self.assertIs(result, tokens)

    def test_mapping_nested_empty_and_noninteger_results_fail_before_enqueue(self):
        for value in ({"input_ids": [1]}, [[1]], [], ["input_ids"], [True], [-1]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "flat list"):
                self.runner.render(SimpleNamespace(apply_chat_template=Mock(return_value=value)), {"text": "question"})

    def test_static24_uses_true_capacity_and_identity_before_model_creation(self):
        class StopBeforeModel(Exception):
            pass

        observed = {}

        def llm(**kwargs):
            observed.update(kwargs)
            raise StopBeforeModel

        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                model="target",
                draft="draft",
                requests="requests.json",
                batches="batches.json",
                output=str(Path(directory) / "fresh"),
                oracles=None,
                workload="columnmap",
                max_tokens=512,
                warmup_cohorts=1,
                repeats=2,
                role="STATIC24",
            )
            with (
                patch.dict(sys.modules, {"vllm": SimpleNamespace(LLM=llm, SamplingParams=object)}),
                patch.object(self.runner, "oracle_module", return_value=object()),
                patch.object(self.runner, "load_population", return_value=([], [{}], {})),
                patch.object(self.runner, "digest", return_value="fixture"),
                self.assertRaises(StopBeforeModel),
            ):
                self.runner.execute(args, 0.0)
        config = observed["additional_config"]["tree_spec_config"]
        self.assertEqual(config, dict(budget=24, candidate_size=64, amtb="OFF", amtb_profile="finite8_15_32_v1"))
        self.assertEqual(observed["speculative_config"]["num_speculative_tokens"], 15)
        self.assertEqual(observed["tensor_parallel_size"], 2)
        rows = [
            dict(
                rank=rank,
                physical_capacity=24,
                native_state_slots=25,
                amtb="OFF",
                profile="finite8_15_32_v1",
                H=15,
                pool=64,
                child_topk=64,
                eager=True,
                target_graphs=0,
                tree_graphs=0,
                failed=False,
            )
            for rank in (0, 1)
        ]
        engine = SimpleNamespace(collective_rpc=lambda *args, **kwargs: rows)
        self.assertEqual(self.runner.identity(engine, "STATIC24"), rows)
        rows[1]["physical_capacity"] = 32
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.runner.identity(engine, "STATIC24")

    def ownership(self):
        external = [f"request-with-hyphens-{i}" for i in range(8)]
        internal = [f"{name}-random{i:02d}" for i, name in enumerate(external)]
        processor = SimpleNamespace(
            request_states={
                key: SimpleNamespace(request_id=key, external_req_id=value, parent_req=None)
                for key, value in zip(internal, external)
            },
            external_req_ids={value: [key] for key, value in zip(internal, external)},
        )
        return SimpleNamespace(llm_engine=SimpleNamespace(output_processor=processor)), internal, external

    def test_native_request_mapping_preserves_arbitrary_external_ids_and_order(self):
        llm, internal, external = self.ownership()
        self.assertEqual(self.runner.external_request_ids(llm, internal), external)
        self.assertEqual(self.runner.external_request_ids(llm, internal[::-1]), external[::-1])
        # No parsing or removal of a guessed random suffix is permitted.
        state = llm.llm_engine.output_processor
        self.assertEqual(set(state.request_states), set(internal))
        state.request_states = {
            value: SimpleNamespace(request_id=value, external_req_id=value, parent_req=None) for value in external
        }
        state.external_req_ids = {value: [value] for value in external}
        self.assertEqual(self.runner.external_request_ids(llm, external), external)

    def test_stale_missing_aliased_and_parent_request_ownership_is_rejected(self):
        for bad in ("extra", "missing", "alias", "parent", "wrong_internal", "duplicate_external"):
            with self.subTest(bad=bad):
                llm, internal, external = self.ownership()
                processor = llm.llm_engine.output_processor
                if bad == "extra":
                    processor.request_states["stale-request"] = processor.request_states[internal[0]]
                elif bad == "missing":
                    processor.request_states.pop(internal[0])
                elif bad == "alias":
                    processor.external_req_ids[external[0]].append("other-internal")
                elif bad == "parent":
                    processor.request_states[internal[0]].parent_req = object()
                elif bad == "wrong_internal":
                    processor.request_states[internal[0]].request_id = "other-internal"
                else:
                    processor.request_states[internal[1]].external_req_id = external[0]
                with self.assertRaises(ValueError):
                    self.runner.external_request_ids(llm, internal)


if __name__ == "__main__":
    unittest.main()
