# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

import ast
import copy
import inspect
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor, MambaSpec
from vllm.v1.worker import replayssm_utils
from vllm.v1.worker import utils as worker_utils
from vllm.v1.worker.gpu import attn_utils as upstream_attn_utils
from vllm.v1.worker.gpu import model_runner as upstream
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_ascend.patch.worker import (
    patch_bind_kv_cache,
    patch_model_runner,  # noqa: F401
)
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils as ascend_attn_utils
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


@pytest.mark.parametrize("is_profiling", [False, True])
def test_initialize_preserves_connector_containers_and_flattens_runner_cache(is_profiling):
    k, v, conv, ssm, single = [torch.empty(3, 4) for _ in range(5)]
    other = torch.empty(3, 4, device="meta")
    caches = {"attention": (k, None, v), "mamba": [conv, ssm], "single": single, "other": other}
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.is_encoder_decoder = False
    runner.speculator = None
    runner.vocab_size = 16
    runner.max_model_len = 128
    runner.cache_config.kv_sharing_fast_prefill = False
    # MagicMock makes aux_output_config.enabled truthy by default; disable it so
    # the test exercises the KV-connector path only (main-only branch).
    runner.vllm_config.aux_output_config.enabled = False
    runner.jit_warmup_registry.activate.side_effect = nullcontext
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[])
    registration_order = []
    runner._register_sparse_kv_caches.side_effect = lambda _: registration_order.append("offload")

    def register_connector(*_args):
        registration_order.append("connector")

    with (
        patch.object(upstream, "init_attn_backend", return_value=([], MagicMock(), [])),
        patch.object(upstream, "maybe_create_adaptive_verification_manager", return_value=None),
        patch.object(upstream, "BlockTables"),
        patch.object(upstream.pcp, "maybe_build_pcp_manager", return_value=None),
        patch.object(upstream, "maybe_build_ubatch_runner", return_value=None),
        patch.object(upstream, "initialize_mamba_ssu_backend"),
        patch.object(upstream, "has_compiled_submodule", return_value=False),
        patch.object(upstream, "ModelCudaGraphManager"),
        patch.object(upstream, "check_attention_cp_compatibility"),
        patch.object(upstream, "init_kv_cache", return_value=caches),
        patch.object(upstream, "get_kv_connector", side_effect=register_connector) as connector,
    ):
        upstream.GPUModelRunner.initialize_kv_cache(runner, config, is_profiling=is_profiling)

    assert [id(tensor) for tensor in runner.kv_caches] == [id(tensor) for tensor in (k, v, conv, ssm, single)]
    runner._register_sparse_kv_caches.assert_called_once_with(caches)
    if is_profiling:
        assert registration_order == ["offload"]
        connector.assert_not_called()
        assert runner.kv_connector is upstream.NO_OP_KV_CONNECTOR
    else:
        assert registration_order == ["offload", "connector"]
        assert connector.call_args.args[1] is caches
        assert type(caches["attention"]) is tuple
        assert type(caches["mamba"]) is list
        assert caches["attention"][2] is v
        assert caches["mamba"][1] is ssm
        assert caches["other"] is other


def test_initialize_builds_aux_output_connector_when_enabled():
    """The vendored initializer keeps upstream's AuxOutput connector wiring."""
    caches = {"attention": torch.empty(3, 4)}
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.is_encoder_decoder = False
    runner.speculator = None
    runner.vocab_size = 16
    runner.max_model_len = 128
    runner.cache_config.kv_sharing_fast_prefill = False
    # Mirror of the case above: exercise the AuxOutput branch only.
    runner.vllm_config.aux_output_config.enabled = True
    connector = MagicMock()
    runner.aux_output_connector = None
    runner.jit_warmup_registry.activate.side_effect = nullcontext
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[])

    with (
        patch.object(upstream, "init_attn_backend", return_value=([], MagicMock(), [])),
        patch.object(upstream, "maybe_create_adaptive_verification_manager", return_value=None),
        patch.object(upstream, "BlockTables"),
        patch.object(upstream.pcp, "maybe_build_pcp_manager", return_value=None),
        patch.object(upstream, "maybe_build_ubatch_runner", return_value=None),
        patch.object(upstream, "initialize_mamba_ssu_backend"),
        patch.object(upstream, "has_compiled_submodule", return_value=False),
        patch.object(upstream, "ModelCudaGraphManager"),
        patch.object(upstream, "check_attention_cp_compatibility"),
        patch.object(upstream, "init_kv_cache", return_value=caches),
        patch.object(upstream, "get_kv_connector"),
        patch.object(upstream, "get_aux_output_connector", return_value=connector) as get_aux,
    ):
        upstream.GPUModelRunner.initialize_kv_cache(runner, config, is_profiling=False)

    # The initializer deep-copies the config, so assert against the resolved one
    # (identity shortcut) instead of comparing the original object by value.
    if vllm_version_is("0.32.0"):
        get_aux.assert_called_once_with(runner.model, runner.vllm_config, runner.kv_cache_config)
    else:
        # Main creates the connector without the KV-cache config and
        # initializes its storage once the layout is resolved.
        get_aux.assert_called_once_with(runner.model, runner.vllm_config)
        connector.initialize_output_storage.assert_called_once_with(runner.kv_cache_config)
    assert runner.aux_output_connector is connector


def test_mrv2_block_copy_preserves_segmented_mamba_storage():
    storage = torch.arange(36, dtype=torch.float32)
    conv = storage[:12].view(3, 4)
    ssm = storage[12:].view(3, 8)
    before_conv, before_ssm = conv.clone(), ssm.clone()
    upstream.copy_kv_cache_blocks_inplace([conv, ssm, conv, ssm], 3, [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)])
    torch.testing.assert_close(conv[2], before_conv[0])
    torch.testing.assert_close(ssm[2], before_ssm[0])
    torch.testing.assert_close(conv[:2], before_conv[:2])
    torch.testing.assert_close(ssm[:2], before_ssm[:2])


class TestInitializationABI(unittest.TestCase):
    """Run exact initializer/constructor source with CPU-only boundary objects."""

    @staticmethod
    def _source_objects(path, names, namespace, class_methods=None):
        tree = ast.parse(path.read_text())
        selected = []
        for node in tree.body:
            if getattr(node, "name", None) not in names:
                continue
            node = copy.deepcopy(node)
            if isinstance(node, ast.ClassDef) and class_methods is not None:
                node.body = [m for m in node.body if isinstance(m, ast.FunctionDef) and m.name in class_methods]
            selected.append(node)
        assert len(selected) == len(names)
        module = ast.Module(body=ast.parse("from __future__ import annotations").body + selected, type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)

    def _initialize(self, resolver, configure=None, kv_cache_config=None):
        native = MagicMock()
        native.deepcopy = copy.deepcopy
        native.DraftModelSpeculator = type("DraftModelSpeculator", (), {})
        native.init_attn_backend.return_value = ([], MagicMock(), [])
        native.maybe_create_adaptive_verification_manager.return_value = None
        native.pcp.maybe_build_pcp_manager.return_value = None
        native.maybe_build_ubatch_runner.return_value = None
        native.has_compiled_submodule.return_value = False
        native.envs.VLLM_USE_BREAKABLE_CUDAGRAPH = False
        native.init_kv_cache.return_value = {}
        runner = MagicMock()
        runner.speculator = None
        runner.is_encoder_decoder = False
        runner.vocab_size = 16
        runner.max_model_len = 128
        runner.decode_query_len = 33
        runner.max_num_reqs = 8
        runner.cache_config.kv_sharing_fast_prefill = False
        runner.vllm_config.aux_output_config.enabled = False
        runner.compilation_config = SimpleNamespace(
            resolve_cudagraph_mode_and_sizes=resolver, static_forward_context={}
        )
        runner.jit_warmup_registry.activate.side_effect = nullcontext
        config = kv_cache_config if kv_cache_config is not None else SimpleNamespace(kv_cache_groups=[])
        if configure is not None:
            configure(native, runner, config)
        namespace = {"upstream": native, "inspect": inspect, "worker_utils": worker_utils}
        self._source_objects(Path(patch_model_runner.__file__), {"initialize_kv_cache"}, namespace)
        namespace["initialize_kv_cache"](runner, config, is_profiling=True)
        return runner, native

    def test_current_resolver_keeps_arguments_and_omits_removed_keyword(self):
        calls = []

        def resolve(support, backend, query_len, **kwargs):
            calls.append((query_len, kwargs))
            return "current_mode"

        runner, native = self._initialize(resolve)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], 33)
        self.assertEqual(
            calls[0][1],
            dict(
                kv_cache_config=runner.kv_cache_config,
                max_num_reqs=8,
                is_profiling=True,
                piecewise_capture_available=False,
            ),
        )
        self.assertEqual(native.ModelCudaGraphManager.call_args.args[2], "current_mode")

    def test_legacy_resolver_still_receives_v2_selection(self):
        calls = []

        def resolve(support, backend, query_len, use_v2_model_runner=False, **kwargs):
            calls.append(use_v2_model_runner)
            return "legacy_mode"

        _, native = self._initialize(resolve)
        self.assertEqual(calls, [True])
        self.assertEqual(native.ModelCudaGraphManager.call_args.args[2], "legacy_mode")

    def test_resolver_body_typeerror_is_not_retried_or_hidden(self):
        calls = []
        failure = TypeError("native resolver body failure")

        def resolve(support, backend, query_len, **kwargs):
            calls.append(query_len)
            raise failure

        with self.assertRaises(TypeError) as caught:
            self._initialize(resolve)
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, [33])

    def _core_namespace(self):
        root = Path(upstream.__file__).parents[4]
        mode = SimpleNamespace(NONE=0)
        namespace = {
            "CUDAGraphMode": mode,
            "logger": MagicMock(),
            "get_pp_group": lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
            "is_breakable_cudagraph_enabled": lambda _: False,
        }
        self._source_objects(
            root / "vllm/v1/worker/gpu/cudagraph_utils.py",
            {"CudaGraphManager", "ModelCudaGraphManager"},
            namespace,
            {"__init__", "_build_lora_dispatch_map", "_init_candidates", "needs_capture"},
        )
        config_tree = ast.parse((root / "vllm/config/vllm.py").read_text())
        config_class = next(n for n in config_tree.body if isinstance(n, ast.ClassDef) and n.name == "VllmConfig")
        helper = copy.deepcopy(
            next(
                n
                for n in config_class.body
                if isinstance(n, ast.FunctionDef) and n.name == "get_decode_cudagraph_query_lens"
            )
        )
        module = ast.Module(body=ast.parse("from __future__ import annotations").body + [helper], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(root / "vllm/config/vllm.py"), "exec"), namespace)
        return root, namespace

    def _ascend_manager(self, namespace, parent=None):
        if parent is not None:
            namespace["ModelCudaGraphManager"] = parent
        source = Path(patch_model_runner.__file__).parents[2] / "worker/v2/aclgraph_utils.py"
        self._source_objects(
            source, {"collect_sorted_captured_token_sizes", "ModelAclGraphManager"}, namespace, {"__init__"}
        )
        return namespace["ModelAclGraphManager"]

    def test_actual_core_none_resolver_and_constructor_use_native_mapping(self):
        root, namespace = self._core_namespace()
        tree = ast.parse((root / "vllm/config/compilation.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CompilationConfig")
        method = copy.deepcopy(
            next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_cudagraph_mode_and_sizes")
        )
        module = ast.Module(body=ast.parse("from __future__ import annotations").body + [method], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(root / "vllm/config/compilation.py"), "exec"), namespace)
        owner = SimpleNamespace(cudagraph_mode=0)
        resolver = namespace["resolve_cudagraph_mode_and_sizes"].__get__(owner)
        backend = ModuleType("vllm.v1.attention.backend")
        backend.AttentionCGSupport = object
        with patch.dict(sys.modules, {backend.__name__: backend}):
            self._initialize(resolver)
        self.assertEqual(owner.cudagraph_mode, 0)
        namespace["inspect"] = inspect
        manager_class = self._ascend_manager(namespace)
        for query_len in (16, 33, 49):
            config = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=8),
                speculative_config=None,
                num_speculative_tokens=query_len - 1,
                compilation_config=object(),
                parallel_config=SimpleNamespace(tensor_parallel_size=2),
            )
            native_helper = namespace["get_decode_cudagraph_query_lens"].__get__(config)
            config.get_decode_cudagraph_query_lens = MagicMock(wraps=native_helper)
            runner = SimpleNamespace(update_stream=object())
            manager = manager_class(config, "cpu", 0, query_len, runner)
            self.assertEqual(manager.decode_max_reqs, {query_len: 8})
            self.assertEqual(manager.decode_query_len, query_len)
            self.assertEqual(manager.capture_sizes, [])
            self.assertIs(manager.update_stream, runner.update_stream)
            config.get_decode_cudagraph_query_lens.assert_called_once_with(query_len)

    def test_graph_manager_legacy_integer_protocol_is_preserved(self):
        calls = []

        class Legacy:
            def __init__(self, config, device, mode, decode_query_len, **kwargs):
                calls.append(decode_query_len)
                self._capture_descs = {}

            def needs_capture(self):
                return False

        manager = self._ascend_manager({"inspect": inspect}, Legacy)
        config = SimpleNamespace(
            get_decode_cudagraph_query_lens=MagicMock(side_effect=AssertionError("legacy helper call"))
        )
        manager(config, "cpu", 0, 33, SimpleNamespace(update_stream=None))
        self.assertEqual(calls, [33])
        config.get_decode_cudagraph_query_lens.assert_not_called()

    def test_graph_manager_unknown_protocol_fails_before_parent_call(self):
        calls = []

        class Unknown:
            def __init__(self, *args, **kwargs):
                calls.append(args)

        manager = self._ascend_manager({"inspect": inspect}, Unknown)
        with self.assertRaisesRegex(TypeError, "decode-query protocol"):
            manager(object(), "cpu", 0, 33, SimpleNamespace(update_stream=None))
        self.assertEqual(calls, [])

    def test_graph_manager_body_typeerror_is_not_retried_or_hidden(self):
        calls = []
        failure = TypeError("native graph constructor body failure")

        class Current:
            def __init__(self, config, device, mode, decode_query_lens, **kwargs):
                calls.append(decode_query_lens)
                raise failure

        manager = self._ascend_manager({"inspect": inspect}, Current)
        config = SimpleNamespace(get_decode_cudagraph_query_lens=lambda _: {33: 8})
        with self.assertRaises(TypeError) as caught:
            manager(config, "cpu", 0, 33, SimpleNamespace(update_stream=None))
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, [{33: 8}])


class TestAllocatorInitializationABI(TestInitializationABI):
    def _cache_fixture(self):
        class Backend:
            @classmethod
            def full_cls_name(cls):
                return ("fixture", "Backend")

            @classmethod
            def get_kv_cache_shape(cls, blocks, block_size, heads, dim, *args):
                return (2, blocks, block_size, heads, dim)

        class StateLayer(MambaBase):
            def get_state_shape(self):
                return ((2, 4), (1, 2, 2))

            def get_state_dtype(self):
                return (torch.float16, torch.float32)

            @property
            def mamba_type(self):
                return None

            def get_attn_backend(self):
                return Backend

        attention = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float16)
        state = MambaSpec(
            block_size=4,
            shapes=((2, 4), (1, 2, 2)),
            dtypes=(torch.float16, torch.float32),
            page_size_padded=attention.page_size_bytes,
        )
        names = ["model.layers.0.attn", "model.layers.1.mamba", "model.layers.2.mamba"]
        layers = {names[0]: SimpleNamespace(get_attn_backend=lambda: Backend, num_heads=1, kv_cache=None)}
        for name in names[1:]:
            layer = StateLayer()
            layer.kv_cache = []
            layer.use_replayssm = True
            layer.use_replayssm_trackers = True
            layer._replayssm_ring_start = torch.empty(0, dtype=torch.int32)
            layer._replayssm_prev_num_accepted = torch.empty(0, dtype=torch.int32)
            layers[name] = layer
        alias = "model.layers.3.attn"
        layers[alias] = SimpleNamespace(
            get_attn_backend=lambda: Backend, num_heads=1, kv_sharing_target_layer_name=names[0], kv_cache=None
        )
        page = attention.page_size_bytes
        config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(size=4 * page, layers=[names[0]], layer_stride=2 * page, block_stride=page, offset=0),
                KVCacheTensor(size=4 * page, layers=names[1:], layer_stride=2 * page, block_stride=page, offset=0),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=[names[0], alias], kv_cache_spec=attention),
                KVCacheGroupSpec(layer_names=names[1:], kv_cache_spec=state),
            ],
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace(model_type="qwen")
            ),
            cache_config=SimpleNamespace(
                cache_dtype="auto", mamba_cache_mode="none", get_resolved_kv_cache_layout=lambda: None
            ),
            attention_config=SimpleNamespace(hisparse_config=None),
            kv_transfer_config=None,
            mamba_config=SimpleNamespace(),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            compilation_config=SimpleNamespace(static_forward_context=layers),
        )
        return config, vllm_config, layers, names, alias

    def _cache_patches(self, config, layers):
        return patch.multiple(
            ascend_attn_utils,
            get_current_vllm_config=lambda: config,
            get_layers_from_vllm_config=lambda *args, **kwargs: layers,
            KVPPConfig=SimpleNamespace(from_vllm_config=lambda _: SimpleNamespace(size=1)),
            enable_sfa=lambda _: False,
            can_share_full_and_sliding_kv_cache=lambda *args: False,
            is_deepseek_v41_cache=lambda _: False,
            requires_padded_page_layout=lambda _: False,
            build_qwen4_kv_cache_layout=lambda *args: None,
            get_layerwise_reuse_config=lambda _: None,
            is_c8_mxfp_kv_quant=lambda _: False,
        )

    def _check_current_init_default_allocator_and_real_tracker_owner(self, device):
        config, vllm_config, layers, names, alias = self._cache_fixture()
        owner = object.__new__(MambaHybridModelState)
        owner.cache_config = SimpleNamespace(use_replayssm=True)
        owner.vllm_config = vllm_config
        owner._align_mode = False
        owner._use_replayssm_trackers = False
        initialized = []

        def configure(native, runner, _config):
            runner.vllm_config = vllm_config
            runner.vllm_config.aux_output_config = SimpleNamespace(enabled=False)
            runner.device = torch.device(device)
            runner.compilation_config.static_forward_context = layers
            native.init_attn_backend.return_value = ([], MagicMock(), [4, 4])
            native.UniformTypeKVCacheSpecs = upstream.UniformTypeKVCacheSpecs
            native.init_kv_cache = upstream_attn_utils.init_kv_cache
            native.get_replayssm_block_copy_tensors = replayssm_utils.get_replayssm_block_copy_tensors

            def initialize(real_config, tables):
                self.assertIs(layers[alias].kv_cache, layers[names[0]].kv_cache)
                self.assertEqual(layers[names[1]].kv_cache[0].shape, (2, 2, 4))
                initialized.append(True)
                MambaHybridModelState.initialize_kv_cache(owner, real_config, tables)

            runner.model_state.initialize_kv_cache = initialize

        with (
            self._cache_patches(vllm_config, layers),
            patch.object(upstream_attn_utils, "get_shared_kv_cache_layers", return_value={alias: names[0]}),
            patch.object(upstream_attn_utils, "allocate_kv_cache", ascend_attn_utils.allocate_kv_cache_main),
            patch.object(upstream_attn_utils, "bind_kv_cache_to_layers", patch_bind_kv_cache.bind_kv_cache_to_layers),
        ):
            runner, _ = self._initialize(lambda *args, **kwargs: 0, configure, config)
        self.assertEqual(initialized, [True])
        self.assertEqual(len(runner.replayssm_block_copy_tensors), 4)
        first, second = (layers[n] for n in names[1:])
        self.assertIs(first._replayssm_ring_start, second._replayssm_ring_start)
        self.assertIs(first._replayssm_prev_num_accepted, second._replayssm_prev_num_accepted)
        self.assertTrue(first._plans_replayssm_decode)
        self.assertFalse(second._plans_replayssm_decode)
        self.assertEqual(first._replayssm_ring_start.device.type, device)
        self.assertEqual(layers[names[0]].kv_cache[0].shape, (2, 4, 1, 4))
        self.assertEqual(first.kv_cache[1].dtype, torch.float32)
        if device == "cpu":
            self.assertEqual(
                first.kv_cache[0].untyped_storage().data_ptr(),
                layers[names[0]].kv_cache[0].untyped_storage().data_ptr(),
            )
            first.kv_cache[0][1].fill_(7)
            self.assertTrue(torch.all(first.kv_cache[0][1] == 7))
            self.assertTrue(torch.all(first.kv_cache[0][0] == 0))

    def test_current_init_default_allocator_and_real_tracker_owner(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                self._check_current_init_default_allocator_and_real_tracker_owner(device)

    def test_custom_allocator_rejection_precedes_allocation_and_binding(self):
        for callback in (lambda size: torch.empty(size, dtype=torch.int8), False):
            config, vllm_config, layers, _, _ = self._cache_fixture()
            before = {name: layer.kv_cache for name, layer in layers.items()}
            with (
                patch.object(upstream_attn_utils, "allocate_kv_cache", ascend_attn_utils.allocate_kv_cache_main),
                patch.object(
                    ascend_attn_utils, "get_current_vllm_config", side_effect=AssertionError("late config read")
                ),
                patch.object(ascend_attn_utils, "_allocate_kv_cache", side_effect=AssertionError("allocation")),
                patch.object(upstream_attn_utils, "bind_kv_caches", side_effect=AssertionError("binding")),
                self.assertRaisesRegex(NotImplementedError, "Extensible KV cache allocation"),
            ):
                upstream_attn_utils.init_kv_cache(
                    layers, config, torch.device("cpu"), [4, 4], vllm_config, allocate=callback
                )
            self.assertTrue(all(layer.kv_cache is before[name] for name, layer in layers.items()))

    def test_legacy_binding_keeps_tracker_sharing_hook(self):
        name = "model.layers.0.mamba"
        layer = SimpleNamespace(kv_cache=None, use_replayssm=True)
        cache = [torch.zeros(2, 2)]
        hook = MagicMock()
        with patch.object(patch_bind_kv_cache.utils, "share_replayssm_ring_trackers", hook, create=True):
            patch_bind_kv_cache.bind_kv_cache_to_layers({name: cache}, {name: layer})
            runner, _ = self._initialize(lambda *args, **kwargs: 0)
            runner.model_state.initialize_kv_cache.assert_not_called()
        self.assertIs(layer.kv_cache, cache)
        hook.assert_called_once_with([name], {name: layer}, None)

    def test_unknown_tracker_owner_rejects_before_binding(self):
        name = "model.layers.0.mamba"
        old_cache = [torch.ones(2, 2)]
        layer = SimpleNamespace(kv_cache=old_cache, use_replayssm=True)
        with (
            patch.object(patch_bind_kv_cache.utils, "share_replayssm_ring_trackers", None, create=True),
            patch.object(MambaHybridModelState, "initialize_kv_cache", lambda *args: None),
            self.assertRaisesRegex(RuntimeError, "supported native tracker owner"),
        ):
            patch_bind_kv_cache.bind_kv_cache_to_layers({name: []}, {name: layer})
        self.assertIs(layer.kv_cache, old_cache)

    def test_disabled_replay_keeps_real_empty_collector_result(self):
        def configure(native, runner, _config):
            state = object.__new__(AscendMambaHybridModelState)
            state.cache_config = SimpleNamespace(use_replayssm=False)
            state._align_mode = False
            state._use_replayssm_trackers = False
            state.get_additional_cg_support = lambda: (None, None)
            runner.model_state = state
            native.get_replayssm_block_copy_tensors = replayssm_utils.get_replayssm_block_copy_tensors

        runner, _ = self._initialize(lambda *args, **kwargs: 0, configure)
        self.assertEqual(runner.replayssm_block_copy_tensors, [])

    def test_ascend_context_mismatch_rejects_before_native_owner_initialization(self):
        for align, trackers in ((True, False), (False, True)):
            with self.subTest(align=align, trackers=trackers):
                observed = {}

                def configure(native, runner, _config, align=align, trackers=trackers, observed=observed):
                    state = object.__new__(AscendMambaHybridModelState)
                    state._align_mode, state._use_replayssm_trackers = align, trackers
                    state.get_additional_cg_support = lambda: (None, None)
                    state.initialize_kv_cache = MagicMock(side_effect=AssertionError("incompatible context"))
                    runner.model_state = state
                    state._mamba_ctx = object()
                    observed.update(native=native, state=state, runner=runner, context=state._mamba_ctx)

                with self.assertRaisesRegex(NotImplementedError, "native-context initialization adapter"):
                    self._initialize(lambda *args, **kwargs: 0, configure)
                observed["state"].initialize_kv_cache.assert_not_called()
                observed["native"].get_replayssm_block_copy_tensors.assert_not_called()
                observed["native"].init_attn_backend.assert_not_called()
                self.assertNotIn("kv_cache_config", observed["runner"].__dict__)
                self.assertIs(observed["state"]._mamba_ctx, observed["context"])

    def test_model_owner_failure_preserves_bound_storage_and_does_not_collect(self):
        failure = TypeError("native model owner failure")
        storage = torch.arange(8)
        before = storage.clone()
        observed = {}

        def configure(native, runner, _config):
            runner.device = torch.device("cpu")
            native.init_kv_cache.return_value = {"layer": storage}
            runner.model_state.initialize_kv_cache.side_effect = failure
            observed.update(native=native, runner=runner)

        with self.assertRaises(TypeError) as caught:
            self._initialize(lambda *args, **kwargs: 0, configure)
        self.assertIs(caught.exception, failure)
        self.assertIs(observed["runner"].kv_caches[0], storage)
        torch.testing.assert_close(storage, before)
        observed["native"].get_replayssm_block_copy_tensors.assert_not_called()
