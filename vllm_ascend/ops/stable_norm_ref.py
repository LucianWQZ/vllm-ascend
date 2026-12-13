# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-row SDK reference for the qualified Target fused-add norm path.

Each SDK invocation has exactly sixteen rows, including the final partial
tile. This includes the padding and copy cost in every consuming role.
"""

import torch
import torch_npu

NORM_ROW_TILE = 16
QUALIFIED_HIDDEN_WIDTH = 5120


def fixed_row_tile_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    effective_weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized values and the actual SDK residual sum."""
    if x.ndim != 2 or x.shape[-1] != QUALIFIED_HIDDEN_WIDTH or residual.shape != x.shape:
        raise ValueError("The fixed-row norm requires [rows, 5120] input and residual")
    if x.dtype != torch.bfloat16 or residual.dtype != x.dtype or effective_weight.dtype != x.dtype:
        raise ValueError("The qualified fixed-row norm requires BF16 operands")
    if effective_weight.shape != (QUALIFIED_HIDDEN_WIDTH,):
        raise ValueError("Expected the effective Gemma weight of width 5120")
    if x.device.type != "npu" or residual.device != x.device or effective_weight.device != x.device:
        raise ValueError("The fixed-row norm requires all operands on one NPU")
    if x.shape[0] == 0:
        return torch.empty_like(x), torch.empty_like(residual)
    outputs, sums = [], []
    for begin in range(0, x.shape[0], NORM_ROW_TILE):
        count = min(NORM_ROW_TILE, x.shape[0] - begin)
        current = x[begin : begin + count].contiguous()
        previous = residual[begin : begin + count].contiguous()
        if count != NORM_ROW_TILE:
            padded = x.new_zeros((NORM_ROW_TILE, x.shape[1]))
            padded[:count].copy_(current)
            padded_residual = residual.new_zeros((NORM_ROW_TILE, residual.shape[1]))
            padded_residual[:count].copy_(previous)
            current, previous = padded, padded_residual
        normalized, _, summed = torch_npu.npu_add_rms_norm(current, previous, effective_weight, epsilon)
        outputs.append(normalized[:count])
        sums.append(summed[:count])
    return torch.cat(outputs, dim=0), torch.cat(sums, dim=0)
