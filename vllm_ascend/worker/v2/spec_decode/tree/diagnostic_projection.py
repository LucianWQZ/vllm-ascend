# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded actual projection operands and isolated exact-apply replays.

Only explicitly installed slow diagnostics call this module. No default inference
path imports it. Replays use the captured bound quant_method.apply and its actual
registered operator, with fresh independent copies of both read operands. They
do not replay an engine or establish equivalence of different committed states.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

MAX_OPERAND_BYTES = 32 << 20
COMMON_QUERIES = 33


def callable_identity(callable_):
    function = getattr(callable_, "__func__", callable_)
    source = inspect.getsource(function)
    filename = inspect.getsourcefile(function)
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "source": filename,
        "first_line": inspect.getsourcelines(function)[1],
        "callable_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "file_sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
    }


def npu_format(value):
    if value.device.type == "cpu":
        return None
    if value.device.type != "npu":
        raise ValueError("Projection diagnostics support only the actual NPU or explicit CPU test operands")
    import torch_npu

    return int(torch_npu.get_npu_format(value))


def layout(value):
    return {
        "shape": tuple(value.shape),
        "stride": tuple(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "npu_format": npu_format(value),
    }


def copy_cpu(value):
    return value.detach().cpu().clone()


def bytes_equal(left, right):
    import torch

    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and bool(torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))
    )


def difference(left, right):
    same = left.shape == right.shape and left.dtype == right.dtype
    changed = (left != right).nonzero() if same else []
    return {
        "same_shape_dtype": same,
        "bytes_equal": bytes_equal(left, right),
        "different_values": len(changed) if same else None,
        "max_absolute_difference": float((left.float() - right.float()).abs().max()) if same else None,
        "first_differences": [
            {"index": position.tolist(), "left": float(left[tuple(position)]), "right": float(right[tuple(position)])}
            for position in changed[:8]
        ],
    }


def fresh_operand(cpu, original_layout, *, query_count=None):
    """Preserve the captured logical stride and NPU format; never reuse a trial's storage."""
    import torch

    shape = list(original_layout["shape"])
    if query_count is not None:
        shape[0] = query_count
        cpu = cpu[:query_count]
    result = torch.empty_strided(shape, original_layout["stride"], dtype=cpu.dtype, device=original_layout["device"])
    result.copy_(cpu)
    if original_layout["npu_format"] is not None:
        import torch_npu

        result = torch_npu.npu_format_cast(result, original_layout["npu_format"])
    expected = {**original_layout, "shape": tuple(shape)}
    if layout(result) != expected or not bytes_equal(copy_cpu(result), cpu):
        raise ValueError("A fresh replay operand does not preserve captured values, dtype, stride or NPU format")
    return result


class ProjectionOperands:
    """One audited native-M operation, one fresh capture file, one bounded replay phase."""

    def __init__(self, *, byte_limit=MAX_OPERAND_BYTES):
        if type(byte_limit) is not int or not 0 < byte_limit <= MAX_OPERAND_BYTES:
            raise ValueError("Require a separate projection-operand cap at most32MiB")
        self.byte_limit = byte_limit
        self.payload = self.owner = self.original_apply = None
        self.saved_path = None
        self.replayed = False

    def begin(self, owner, quant_method, original_apply, x, bias, *, route):
        if self.payload is not None or bias is not None:
            raise ValueError("Capture only one actual bias-free projection")
        weight = owner.weight
        if (
            x.ndim != 2
            or weight.ndim != 2
            or x.shape[0] not in (33, 49)
            or x.shape[1] != weight.shape[1]
            or x.dtype != weight.dtype
            or x.device != weight.device
            or tuple(x.stride()) != (x.shape[1], 1)
            or tuple(weight.stride()) != (weight.shape[1], 1)
        ):
            raise ValueError("Require the audited contiguous native M33/M49 logical projection layout")
        size = x.numel() * x.element_size() + weight.numel() * weight.element_size()
        size += x.shape[0] * weight.shape[0] * x.element_size()
        if size > self.byte_limit:
            raise ValueError("Actual full projection operands/output exceed the separate cap before copying")
        self.owner, self.original_apply = owner, original_apply
        self.original_weight = weight
        self.original_weight_version = int(weight._version)
        self.payload = {
            "schema": "gsm-target2-outproj-exact-operands-v1",
            "native_M": int(x.shape[0]),
            "input": copy_cpu(x),
            "weight": copy_cpu(weight),
            "input_layout": layout(x),
            "weight_layout": layout(weight),
            "apply_callable": callable_identity(original_apply),
            "quant_method_class": f"{type(quant_method).__module__}.{type(quant_method).__qualname__}",
            "actual_route": route,
            "bias_is_none": True,
            "copied_tensor_payload_bytes": size,
            "tensor_payload_byte_limit": self.byte_limit,
            "captured_before_original_apply": True,
            "physical_state_replay_qualified": False,
            "operator_local_replay_qualified": False,
        }

    def finish(self, result):
        if self.payload is None or "output" in self.payload:
            raise ValueError("The actual projection result must complete once")
        if tuple(result.shape) != (self.payload["native_M"], self.original_weight.shape[0]):
            raise ValueError("Unexpected actual local projection output")
        self.payload["output"] = copy_cpu(result)
        self.payload["output_layout"] = layout(result)
        self.check_original_weight()

    def check_original_weight(self):
        if (
            self.owner.weight is not self.original_weight
            or int(self.owner.weight._version) != self.original_weight_version
            or layout(self.owner.weight) != self.payload["weight_layout"]
            or not bytes_equal(copy_cpu(self.owner.weight), self.payload["weight"])
        ):
            raise ValueError("The original physical weight changed during the diagnostic")

    def save(self, path, *, target_rows, committed_snapshot, layer0_snapshot):
        import torch

        if self.saved_path is not None or path.exists() or "output" not in self.payload:
            raise ValueError("Save one completed actual projection to a fresh file")
        self.payload.update(
            target_id=2,
            computed_prefix=81,
            target_rows=target_rows,
            committed_read_snapshot=str(committed_snapshot),
            layer0_snapshot=str(layer0_snapshot),
            source_file=__file__,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        torch.save(self.payload, path)
        self.saved_path = path

    def replay(self, *, drain):
        """Call the captured exact bound apply on fresh x/weight copies after request retirement."""
        import torch

        if self.saved_path is None or self.replayed:
            raise ValueError("Replay once after a completed capture")
        self.replayed = True
        self.check_original_weight()
        native_m = self.payload["native_M"]
        trials = [("A1", native_m), ("A2", native_m)]
        if native_m == 49:
            trials += [("B1", COMMON_QUERIES), ("B2", COMMON_QUERIES)]
        trials += [("A3", native_m)]
        results, values = [], {}
        with torch.inference_mode():
            for name, count in trials:
                x = fresh_operand(self.payload["input"], self.payload["input_layout"], query_count=count)
                weight = fresh_operand(self.payload["weight"], self.payload["weight_layout"])
                # The frozen actual apply reads only layer.weight. Its bound quant_method
                # and registered operator are retained; a new holder supplies an independent weight.
                holder = SimpleNamespace(weight=weight)
                drain()
                output = self.original_apply(holder, x, None)
                drain()
                if not bytes_equal(copy_cpu(x), self.payload["input"][:count]) or not bytes_equal(
                    copy_cpu(weight), self.payload["weight"]
                ):
                    raise ValueError("The actual projection mutated a replay input or weight")
                values[name] = copy_cpu(output)
                results.append(
                    {
                        "trial": name,
                        "M": count,
                        "input_layout": layout(x),
                        "weight_layout": layout(weight),
                        "output_layout": layout(output),
                        "fresh_independent_input_and_weight_bytes_verified": True,
                        "vs_actual_native_output": difference(values[name], self.payload["output"])
                        if count == native_m
                        else None,
                    }
                )
        self.check_original_weight()
        same_native = all(bytes_equal(values[name], self.payload["output"]) for name in ("A1", "A2", "A3"))
        same_small = native_m != 49 or bytes_equal(values["B1"], values["B2"])
        cross_shape = difference(values["A1"][:COMMON_QUERIES], values["B1"]) if native_m == 49 else None
        return {
            "schema": "gsm-target2-outproj-exact-apply-replay-v1",
            "capture": str(self.saved_path),
            "trials": results,
            "native_M": native_m,
            "all_native_M_replays_reproduce_actual_full_output": same_native,
            "small_M_replays_repeatable": same_small,
            "A_native_common33_vs_B33": cross_shape,
            "operator_local_replay_qualified": same_native and same_small,
            "controlled_M_sensitivity_confirmed": bool(
                same_native and same_small and cross_shape is not None and not cross_shape["bytes_equal"]
            ),
            "same_quant_method_bound_apply": True,
            "same_registered_operator_as_native": True,
            "replay_layer_is_independent_weight_holder": True,
            "original_physical_weight_preserved": True,
            "physical_state_replay_qualified": False,
            "unique_low_level_kernel_identified": False,
            "performance_run": False,
            "outputs": values,
        }
