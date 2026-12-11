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
    return fixed_row_tile_linear(x, layer.weight, bias, row_tile=self._target_row_tile)


def enable_target_reference_matrix_methods(language_model, *, decoder_row_tile: int = 16, head_row_tile: int = 16):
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
    for _, module, head in selected:
        previous = module.quant_method
        replacement = FixedRowTargetHeadMethod() if head else FixedRowTargetLinearMethod()
        replacement.__dict__.update(previous.__dict__)
        replacement._target_row_tile = head_row_tile if head else (16 if id(module) in ba_ids else decoder_row_tile)
        module.quant_method = replacement
        module.skip_weight_nz_conversion = True
    language_model._target_numerics_matrix_count = len(selected)
    language_model._target_numerics_decoder_row_tile = decoder_row_tile
    language_model._target_numerics_ba_fixed16_count = len(ba_ids)
    language_model._target_numerics_head_row_tile = head_row_tile
    language_model._target_numerics_head_alias_rule = f"All actual aliased-head calls use fixed{head_row_tile}"
