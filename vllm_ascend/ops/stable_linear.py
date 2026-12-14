# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-row linear reference for bounded batch-shape investigations.

This module is not installed in the default linear path. The reference fixes the
vendor primitive's row count while retaining work proportional to actual rows.
Cross-shape and row-position invariance must be established on the target NPU.
"""

import torch
import torch.nn.functional as functional

LINEAR_ROW_TILE = 16
BMM16_EXECUTION = "bmm16_two_families_v1"
FIXED_ROW_EXECUTION = "fixed_row_tile"
BMM16_WEIGHT_SHAPES = ((48, 5120), (5120, 3072))
BMM16_MIN_ROWS = 32
BMM16_MAX_ROWS = 128


def use_bmm16(rows: int, weight_shape: tuple[int, ...], bias_present: bool = False) -> bool:
    """Keep the candidate inside its explicitly tested arithmetic support."""
    return not bias_present and tuple(weight_shape) in BMM16_WEIGHT_SHAPES and BMM16_MIN_ROWS <= rows <= BMM16_MAX_ROWS


def bmm16_two_family_linear(x: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    """Batch canonical 16-row tiles for two qualified decoder families only."""
    import torch_npu

    rows = x.reshape(-1, x.shape[-1])
    count, width = rows.shape
    if not use_bmm16(count, tuple(weight.shape), bias is not None):
        return fixed_row_tile_linear(x, weight, bias)
    batches = (count + LINEAR_ROW_TILE - 1) // LINEAR_ROW_TILE
    if count % LINEAR_ROW_TILE:
        padded = rows.new_zeros((batches * LINEAR_ROW_TILE, width))
        padded[:count].copy_(rows)
    else:
        padded = rows.contiguous()
    right = weight.transpose(0, 1).unsqueeze(0)
    output = torch_npu.npu_bmmV2(padded.reshape(batches, LINEAR_ROW_TILE, width), right, [])
    return output.reshape(-1, weight.shape[0])[:count].reshape(*x.shape[:-1], weight.shape[0])


def fixed_row_tile_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    row_tile: int = LINEAR_ROW_TILE,
) -> torch.Tensor:
    """Apply a declared, fixed-row primitive to complete and partial tiles."""
    if row_tile not in (16, 64):
        raise ValueError("Only qualified fixed16 and candidate fixed64 tiles exist")
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("Expected [..., K] input and [N, K] weight")
    rows = x.reshape(-1, x.shape[-1])
    if rows.shape[0] == 0:
        return functional.linear(x, weight, bias)
    output = torch.empty((rows.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    for start in range(0, rows.shape[0], row_tile):
        count = min(row_tile, rows.shape[0] - start)
        if count == row_tile:
            tile = rows[start : start + count].contiguous()
        else:
            tile = rows.new_zeros((row_tile, rows.shape[1]))
            tile[:count].copy_(rows[start : start + count])
        output[start : start + count].copy_(functional.linear(tile, weight, bias)[:count])
    return output.reshape(*x.shape[:-1], weight.shape[0])


def _fixed_target_matrix_apply(self, layer, x, bias=None):
    """Pure local matrix arithmetic; all TP/state operations stay with callers."""
    import torch_npu

    if (
        x.dtype != torch.bfloat16
        or layer.weight.dtype != x.dtype
        or x.device.type != "npu"
        or layer.weight.device != x.device
        or torch_npu.get_npu_format(layer.weight) != 2
    ):
        raise ValueError("The fixed-row Target reference requires BF16 ND weights on one NPU")
    if self._target_linear_execution == BMM16_EXECUTION:
        return bmm16_two_family_linear(x, layer.weight, bias)
    return fixed_row_tile_linear(x, layer.weight, bias, row_tile=self._target_row_tile)


def enable_target_reference_matrix_methods(
    language_model,
    *,
    decoder_row_tile: int = 16,
    head_row_tile: int = 16,
    linear_execution: str = FIXED_ROW_EXECUTION,
):
    """Install local subclasses for 304 decoder matrices and their shared head.

    The independent Target head is subsequently aliased by the current drafter;
    all calls through that alias intentionally use its declared common tile.
    In the mixed64 candidate, the 48 small GDN BA projections retain fixed16:
    their actual fixed64 primitive failed a semantic row-permutation check.
    Embedding lookup, the drafter decoder, vision, and TP operations are unchanged.
    """
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    if decoder_row_tile not in (16, 64) or head_row_tile not in (16, 64):
        raise ValueError("Unsupported Target matrix row tile")
    if linear_execution not in (FIXED_ROW_EXECUTION, BMM16_EXECUTION):
        raise ValueError("Unsupported Target matrix execution")
    if linear_execution == BMM16_EXECUTION and (decoder_row_tile, head_row_tile) != (16, 16):
        raise ValueError("The two-family BMM candidate requires the common fixed16 arithmetic")

    class FixedRowTargetLinearMethod(AscendUnquantizedLinearMethod):
        apply = _fixed_target_matrix_apply

    class FixedRowTargetHeadMethod(UnquantizedEmbeddingMethod):
        apply = _fixed_target_matrix_apply

    selected = []
    for name, module in language_model.named_modules():
        decoder, head = name.startswith("model.layers."), name == "lm_head"
        method, weight = getattr(module, "quant_method", None), getattr(module, "weight", None)
        if not (decoder or head) or method is None or weight is None or weight.ndim != 2:
            continue
        expected = UnquantizedEmbeddingMethod if head else AscendUnquantizedLinearMethod
        if (
            type(method) is not expected
            or weight.dtype != torch.bfloat16
            or getattr(module, "custom_op", None) is not None
        ):
            raise ValueError("Unsupported matrix method in the common fixed-row reference")
        selected.append((name, module, head))
    if (
        len(selected) != 305
        or sum(head for _, _, head in selected) != 1
        or len({id(module.quant_method) for _, module, _ in selected}) != 305
        or getattr(language_model.logits_processor, "head_dtype", None) not in (None, torch.bfloat16)
    ):
        raise ValueError("Common fixed-row reference requires 304 decoder matrices and its BF16 head")
    ba_ids = set()
    if decoder_row_tile == 64:
        for name, module, head in selected:
            is_ba = name.endswith(".linear_attn.in_proj_ba")
            if is_ba != (tuple(module.weight.shape) == (48, 5120)):
                raise ValueError("Mixed64 requires the exact qualified GDN BA names and shapes")
            if is_ba:
                ba_ids.add(id(module))
        if len(ba_ids) != 48:
            raise ValueError("Mixed64 requires all 48 GDN BA projections to retain fixed16")
    bmm_ids = {
        id(module) for _, module, head in selected if not head and tuple(module.weight.shape) in BMM16_WEIGHT_SHAPES
    }
    if linear_execution == BMM16_EXECUTION and len(bmm_ids) != 112:
        raise ValueError("The two-family BMM candidate requires exactly 112 decoder matrices")
    for _, module, head in selected:
        previous = module.quant_method
        replacement = FixedRowTargetHeadMethod() if head else FixedRowTargetLinearMethod()
        replacement.__dict__.update(previous.__dict__)
        replacement._target_row_tile = head_row_tile if head else (16 if id(module) in ba_ids else decoder_row_tile)
        replacement._target_linear_execution = (
            BMM16_EXECUTION if linear_execution == BMM16_EXECUTION and id(module) in bmm_ids else FIXED_ROW_EXECUTION
        )
        module.quant_method = replacement
        module.skip_weight_nz_conversion = True
    language_model._target_numerics_matrix_count = len(selected)
    language_model._target_numerics_decoder_row_tile = decoder_row_tile
    language_model._target_numerics_ba_fixed16_count = len(ba_ids)
    language_model._target_numerics_head_row_tile = head_row_tile
    language_model._target_linear_execution = linear_execution
    language_model._target_numerics_head_alias_rule = f"All actual aliased-head calls use fixed{head_row_tile}"
