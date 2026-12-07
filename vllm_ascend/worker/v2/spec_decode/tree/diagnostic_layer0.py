# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit, bounded observations of one real Target2 layer; never replay."""

from __future__ import annotations

import copy
import hashlib
import inspect
import re
from collections import Counter
from functools import partial
from pathlib import Path

COMMON_QUERIES = 33
TARGET_ID = 2
COMPUTED_PREFIX = 81
MAX_PAYLOAD_BYTES = 32 << 20


class TokenCopies:
    """Fresh copies at every observation, including reused or mutated buffers."""

    def __init__(self, actual_tokens, limit):
        if actual_tokens not in (33, 49) or type(limit) is not int or not 0 < limit <= MAX_PAYLOAD_BYTES:
            raise ValueError("Layer0 evidence needs native M33/M49 and a cap of at most 32MiB")
        self.actual_tokens, self.limit, self.bytes = int(actual_tokens), limit, 0

    def copy_selected(self, value, selected, *, rows_per_query, query_axis, path):
        size = selected.numel() * selected.element_size()
        if self.bytes + size > self.limit:
            raise ValueError(f"{path}: Layer0 activation evidence would exceed its byte cap before clone")
        self.bytes += size
        return {
            "source_shape": tuple(value.shape),
            "source_stride": tuple(value.stride()),
            "selected_shape": tuple(selected.shape),
            "rows_per_query": rows_per_query,
            "query_axis": query_axis,
            "dtype": str(value.dtype),
            "values": selected.detach().cpu().clone(),
        }

    def record_mrope_positions(self, value, rope_state, *, path):
        base = rope_state.positions
        layout = f"{path}: shape={tuple(value.shape)}, stride={tuple(value.stride())}, queries={self.actual_tokens}"
        if (
            rope_state.num_dims != 3
            or tuple(value.shape) != (3, self.actual_tokens)
            or len(base.shape) != 2
            or base.shape[0] != 3
            or base.shape[1] < self.actual_tokens
            or value.dtype != base.dtype
            or value.device != base.device
            or tuple(value.stride()) != tuple(base.stride())
            or value.data_ptr() != base.data_ptr()
        ):
            raise ValueError(f"{layout}; require the current 3-channel rope buffer prefix alias")
        return self.copy_selected(value, value[:, :COMMON_QUERIES], rows_per_query=1, query_axis=1, path=path)

    def record(self, value, *, allow_flattened=False, path="operand"):
        if hasattr(value, "detach") and hasattr(value, "numel"):
            shape = tuple(value.shape)
            layout = f"{path}: shape={shape}, stride={tuple(value.stride())}, queries={self.actual_tokens}"
            if not shape or shape[0] < self.actual_tokens or shape[0] % self.actual_tokens:
                raise ValueError(f"{layout}; no proven query-major activation layout")
            rows_per_query = shape[0] // self.actual_tokens
            if rows_per_query != 1 and not allow_flattened:
                raise ValueError(f"{layout}; only the audited gated norm may flatten heads into the query axis")
            return self.copy_selected(
                value, value[: COMMON_QUERIES * rows_per_query], rows_per_query=rows_per_query, query_axis=0, path=path
            )
        if value is None or type(value) in (bool, int, float):
            return value
        if isinstance(value, str) and len(value) <= 256:
            return value
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            return {
                key: self.record(item, allow_flattened=allow_flattened, path=f"{path}.{key}")
                for key, item in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [
                self.record(item, allow_flattened=allow_flattened, path=f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
        raise TypeError(f"{path}: unsupported live input/output; do not silently omit an operand")


def operand_layouts(value):
    if hasattr(value, "detach") and hasattr(value, "numel"):
        return {"shape": tuple(value.shape), "stride": tuple(value.stride()), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {key: operand_layouts(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [operand_layouts(item) for item in value]
    return {"type": type(value).__qualname__}


def tensor_version(value):
    try:
        return int(value._version)
    except (AttributeError, RuntimeError):
        # Live activations can be inference tensors without a version counter.
        return None


def tensor_identity(value):
    return {
        **operand_layouts(value),
        "device": str(value.device),
        "object_id": id(value),
        "data_ptr": value.data_ptr(),
        "version": tensor_version(value),
    }


def parameter_versions(module):
    return {
        name: {"object_id": id(parameter), "version": int(parameter._version)}
        for name, parameter in module.named_parameters(recurse=False)
    }


def module_identity(module, method, path):
    original = getattr(module, method)
    function = getattr(original, "__func__", original)
    return {
        "module_path": path,
        "method": method,
        "class": f"{type(module).__module__}.{type(module).__qualname__}",
        "source": inspect.getsourcefile(function),
        "quant_method": type(getattr(module, "quant_method", None)).__qualname__,
        "custom_op": type(getattr(module, "custom_op", None)).__qualname__,
        "parameters": {
            name: {"shape": tuple(value.shape), "dtype": str(value.dtype), "version": int(value._version)}
            for name, value in module.named_parameters(recurse=False)
        },
        "buffers_not_copied": [name for name, _ in module.named_buffers(recurse=False)],
    }


class Layer0Observation:
    """Wrap only the loaded target's actual layer0 instances, without recomputing."""

    def __init__(self, trace, *, byte_limit, projection_operands=False):
        if type(byte_limit) is not int or not 0 < byte_limit <= MAX_PAYLOAD_BYTES:
            raise ValueError("Require a positive layer0 payload cap of at most 32MiB before installing")
        self.trace, self.byte_limit = trace, byte_limit
        self.active = self.finished = False
        self.events, self.copies = [], None
        self.inventory, self.required = {}, set()
        self.rope_state = None
        self.out_proj_owner = self.out_proj_quant = self.out_proj_operand = None
        self.out_proj_pre_tp = None
        self.projection_operands_requested = projection_operands
        self.projection_operands = None

    def install(self):
        self.rope_state = getattr(getattr(self.trace.runner, "model_state", None), "rope_state", None)
        modules = dict(self.trace.runner.model.named_modules())
        matches = [(name, item) for name, item in modules.items() if re.search(r"(?:^|\.)layers\.0$", name)]
        if len(matches) != 1:
            raise ValueError("Require one actual target layer0, without guessing a wrapper path")
        name, layer = matches[0]
        if (
            layer.layer_type != "linear_attention"
            or getattr(layer.mlp, "expert_gate", None) is not None
            or getattr(layer, "use_attn_reduce_scatter_for_moe", False)
            or getattr(layer, "layer_scale", False)
        ):
            raise ValueError("This observation supports the audited dense GDN layer only")
        gdn, mlp = layer.linear_attn, layer.mlp
        if self.trace.runner.compilation_config.static_forward_context.get(gdn.prefix) is not gdn:
            raise ValueError("The wrapped GDN instance is not the registered custom-op state owner")
        self.out_proj_owner, self.out_proj_quant = gdn.out_proj, getattr(gdn.out_proj, "quant_method", None)
        if self.out_proj_quant is None or not callable(getattr(self.out_proj_quant, "apply", None)):
            raise ValueError("Require the actual layer0 out projection quant_method.apply")
        self.trace.patch(
            self.out_proj_quant, "apply", partial(self.observe_out_proj_apply, self.out_proj_owner, self.out_proj_quant)
        )
        projections = (
            ("in_proj_qkv", "in_proj_ba", "in_proj_z")
            if hasattr(gdn, "in_proj_qkv")
            else ("in_proj_qkvz", "in_proj_ba")
        )
        bindings = [("input_norm", layer.input_layernorm, "forward")]
        bindings += [(f"gdn.{key}", getattr(gdn, key), "forward") for key in projections]
        bindings += [
            ("gdn.core", gdn, "_forward_core"),
            ("gdn.gated_norm", gdn.norm, "forward"),
            ("gdn.out_proj", gdn.out_proj, "forward"),
            ("post_attention_norm", layer.post_attention_layernorm, "forward"),
            ("mlp.gate_up_proj", mlp.gate_up_proj, "forward"),
            ("mlp.activation", mlp.act_fn, "forward"),
            ("mlp.down_proj", mlp.down_proj, "forward"),
        ]
        paths = {id(item): path for path, item in modules.items()}
        for label, owner, method in bindings:
            self.inventory[label] = module_identity(owner, method, paths[id(owner)])
            if label != "mlp.activation":
                self.required.add(label)
            self.trace.patch(owner, method, partial(self.observe, label, owner))
        self.inventory["layer0"] = module_identity(layer, "forward", name)
        self.trace.patch(layer, "forward", self.forward_layer)

    @staticmethod
    def drain():
        import torch

        torch.npu.synchronize()

    def observe_out_proj_apply(self, owner, quant_method, original, *args, **kwargs):
        if not self.active or self.out_proj_operand is None:
            return original(*args, **kwargs)
        bound = inspect.signature(original).bind(*args, **kwargs)
        bound.apply_defaults()
        operands = dict(bound.arguments)
        if set(operands) != {"layer", "x", "bias"}:
            raise ValueError("Unexpected actual out projection apply operands")
        layer, x, bias = (operands[key] for key in ("layer", "x", "bias"))
        attrs = {
            key: getattr(owner, key, None)
            for key in ("input_is_parallel", "reduce_results", "tp_size", "tp_rank", "skip_bias_add", "return_bias")
        }
        if (
            layer is not owner
            or owner.quant_method is not quant_method
            or x is not self.out_proj_operand
            or getattr(owner, "custom_op", None) is not None
            or attrs["input_is_parallel"] is not True
            or attrs["reduce_results"] is not True
            or attrs["tp_size"] != 2
            or attrs["tp_rank"] not in (0, 1)
            or owner.bias is not None
            or bias is not None
        ):
            raise ValueError("Require the current bias-free TP2 out projection operand/instance and native route")
        if self.out_proj_pre_tp is not None:
            raise ValueError("The actual out projection apply must execute exactly once")
        weight = owner.weight
        if (
            len(weight.shape) != 2
            or tuple(x.shape) != (self.copies.actual_tokens, weight.shape[1])
            or x.device != weight.device
        ):
            raise ValueError("Unexpected actual out projection GEMM input/weight layout")
        before = tensor_identity(x), tensor_identity(weight)
        if self.projection_operands_requested:
            import torch
            from vllm.model_executor.layers.linear import RowParallelLinear

            from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod, unquantized_gemm
            from vllm_ascend.worker.v2.spec_decode.tree.diagnostic_projection import (
                ProjectionOperands,
                callable_identity,
            )

            if (
                type(quant_method) is not AscendUnquantizedLinearMethod
                or original.__func__ is not AscendUnquantizedLinearMethod.apply
                or not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::unquantized_gemm", "PrivateUse1")
            ):
                raise ValueError("Exact projection replay needs the audited current unquantized registered apply route")
            self.projection_operands = ProjectionOperands()
            self.projection_operands.begin(
                owner,
                quant_method,
                original,
                x,
                bias,
                route={
                    "owner_forward": callable_identity(type(owner).forward),
                    "base_row_parallel_forward": callable_identity(RowParallelLinear.forward),
                    "registered_operator": str(torch.ops.vllm.unquantized_gemm.default._schema),
                    "registered_privateuse1_implementation": callable_identity(unquantized_gemm),
                    "dispatch_table": torch._C._dispatch_dump_table("vllm::unquantized_gemm"),
                    "custom_op_is_none": True,
                    "attributes": attrs,
                    "unique_low_level_kernel_identified": False,
                },
            )
        result = original(*args, **kwargs)
        self.drain()
        if before != (tensor_identity(x), tensor_identity(owner.weight)):
            raise ValueError("An out projection input identity/version or weight changed during apply")
        if (
            tuple(result.shape) != (self.copies.actual_tokens, weight.shape[0])
            or result.dtype != x.dtype
            or result.device != x.device
        ):
            raise ValueError("Unexpected local out projection result layout or dtype")
        if self.projection_operands is not None:
            self.projection_operands.finish(result)
        function = getattr(original, "__func__", original)
        self.out_proj_pre_tp = {
            "schema": "gsm-layer0-out-proj-pre-tp-v1",
            "call_count": 1,
            "attributes": attrs,
            "quant_method_class": f"{type(quant_method).__module__}.{type(quant_method).__qualname__}",
            "apply_source": inspect.getsourcefile(function),
            "input_reference": "gdn.out_proj.inputs.input_",
            "input_is_current_module_operand": True,
            "quant_method_is_current_instance": True,
            "input_identity": before[0],
            "weight_identity": before[1],
            "bias_is_none": True,
            "weight_values_not_copied": True,
            "input_version_available": before[0]["version"] is not None,
            "output_parallel": self.copies.record(result, path="gdn.out_proj.pre_tp.output_parallel"),
            "copied_before_return_to_row_parallel_forward": True,
            "diagnostic_device_drain_before_clone": True,
        }
        return result

    def observe(self, label, owner, original, *args, **kwargs):
        if not self.active:
            return original(*args, **kwargs)
        bound = inspect.signature(original).bind(*args, **kwargs)
        bound.apply_defaults()
        operands = dict(bound.arguments)
        output_buffer = operands.pop("core_attn_out") if label == "gdn.core" else None
        self.drain()
        versions = parameter_versions(owner)
        flattened = label == "gdn.gated_norm"
        record = {
            "stage": label,
            "call_index": len(self.events),
            "inputs": self.copies.record(operands, allow_flattened=flattened, path=f"{label}.inputs"),
        }
        self.events.append(record)
        if label == "gdn.out_proj":
            if owner is not self.out_proj_owner or self.out_proj_operand is not None or "input_" not in operands:
                raise ValueError("Unexpected out projection module entry or nested call")
            self.out_proj_operand = operands["input_"]
        try:
            result = original(*args, **kwargs)
        finally:
            if label == "gdn.out_proj":
                self.out_proj_operand = None
        self.drain()
        record["outputs"] = self.copies.record(
            {"return": result, "core_attn_out": output_buffer} if label == "gdn.core" else result,
            allow_flattened=flattened,
            path=f"{label}.outputs",
        )
        if versions != parameter_versions(owner):
            raise ValueError("A module parameter changed during the observation")
        record["parameter_versions"] = versions
        return result

    def record_entry(self, operands):
        current_rope = getattr(getattr(self.trace.runner, "model_state", None), "rope_state", None)
        if current_rope is not self.rope_state:
            raise ValueError("layer0_entry.positions: current rope_state owner changed after hook installation")
        entry = {}
        for name, value in operands.items():
            path = f"layer0_entry.{name}"
            entry[name] = (
                self.copies.record_mrope_positions(value, current_rope, path=path)
                if name == "positions" and current_rope is not None
                else self.copies.record(value, path=path)
            )
        return entry

    def forward_layer(self, original, *args, **kwargs):
        if self.trace.target_id != TARGET_ID:
            return original(*args, **kwargs)
        if self.finished or self.active:
            raise ValueError("Target2 layer0 must execute exactly once in this diagnostic")
        current = self.trace.current
        rows = current["rows"]
        if len(rows) != 1 or not rows[0]["tree_verification"] or rows[0]["computed_prefix_before"] != COMPUTED_PREFIX:
            raise ValueError("Require the real BS1 first-tree boundary at computed-prefix 81")
        pre_state = self.trace.path.with_name(f"{self.trace.path.stem}.target2.pre.pt")
        if not pre_state.is_file():
            raise ValueError("Require the same execution's bounded committed-read snapshot before layer0")
        self.copies = TokenCopies(current["num_tokens"], self.byte_limit)
        bound = inspect.signature(original).bind(*args, **kwargs)
        bound.apply_defaults()
        operands = dict(bound.arguments)
        current_rope = getattr(getattr(self.trace.runner, "model_state", None), "rope_state", None)
        self.trace.emit(
            "layer0_entry_layout",
            target_id=TARGET_ID,
            actual_queries=self.copies.actual_tokens,
            arguments=operand_layouts(operands),
            mrope_owner_unchanged=current_rope is self.rope_state,
            mrope_num_dims=None if current_rope is None else current_rope.num_dims,
            mrope_buffer=None if current_rope is None else operand_layouts(current_rope.positions),
        )
        self.active = True
        try:
            self.drain()
            entry = self.record_entry(operands)
            result = original(*args, **kwargs)
            self.drain()
            exit_values = self.copies.record(result, path="layer0_exit")
        finally:
            self.active = False
        counts = Counter(event["stage"] for event in self.events)
        if any(counts[label] != 1 for label in self.required) or counts["mlp.activation"] > 1:
            raise ValueError("Missing or repeated actual layer0 stage; do not invent a complete operator chain")
        if self.out_proj_pre_tp is None:
            raise ValueError("Missing actual out projection apply return before TP")
        import torch

        filename = self.trace.path.with_name(f"{self.trace.path.stem}.target2.layer0.pt")
        if filename.exists():
            raise ValueError("Use a fresh layer0 evidence file")
        payload = {
            "schema": "gsm-target2-layer0-observation-v1",
            "target_id": TARGET_ID,
            "target_rows": copy.deepcopy(rows),
            "target_actual_tokens": int(current["num_tokens"]),
            "common_queries": COMMON_QUERIES,
            "committed_read_snapshot": str(pre_state),
            "layer0_entry": entry,
            "events": self.events,
            "layer0_exit": exit_values,
            "inventory": self.inventory,
            "out_proj_pre_tp": self.out_proj_pre_tp,
            "activation_module_called": bool(counts["mlp.activation"]),
            "copied_tensor_payload_bytes": self.copies.bytes,
            "tensor_payload_byte_limit": self.byte_limit,
            "diagnostic_device_drains": True,
            "parameter_values_not_copied": True,
            "physical_state_replay_qualified": False,
            "operator_local_replay_qualified": False,
            "source_file": __file__,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        torch.save(payload, filename)
        if self.projection_operands is not None:
            projection_file = self.trace.path.with_name(f"{self.trace.path.stem}.target2.outproj.pt")
            self.projection_operands.save(
                projection_file,
                target_rows=copy.deepcopy(rows),
                committed_snapshot=pre_state,
                layer0_snapshot=filename,
            )
            self.trace.emit(
                "projection_operands_snapshot",
                target_id=TARGET_ID,
                path=str(projection_file),
                copied_tensor_payload_bytes=self.projection_operands.payload["copied_tensor_payload_bytes"],
                operator_local_replay_qualified=False,
                physical_state_replay_qualified=False,
            )
        self.finished = True
        self.trace.emit(
            "layer0_snapshot",
            target_id=TARGET_ID,
            path=str(filename),
            common_queries=COMMON_QUERIES,
            copied_tensor_payload_bytes=self.copies.bytes,
            operator_local_replay_qualified=False,
            physical_state_replay_qualified=False,
        )
        return result
