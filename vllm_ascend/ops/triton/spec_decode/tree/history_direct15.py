# SPDX-License-Identifier: Apache-2.0
"""Strict N15/C15 wrapper; the existing N24 wrapper and shared kernel are unchanged."""

import torch
from vllm.triton_utils import triton

from .history_direct import _build_history_frontier_kernel
from .history_index_layout import ENTRY_WIDTH, MAX_CONTEXT, TABLE_CAPACITY


def build_history_frontier15(
    candidate_ids,
    sorted_values,
    sorted_slots,
    layout,
    *,
    tables,
    last_positions,
    all_token_ids,
    request_slots,
    root_positions,
    roots,
    prompt_lengths,
    metrics,
    root_position_stride=1,
    core=11,
):
    from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import _validate_inputs

    if core != 11:
        raise ValueError("Only frozen N15 core11/tail4 is implemented")
    _validate_inputs(candidate_ids, sorted_values, sorted_slots, layout, 15, allow_continuous_budget=True)
    requests, depth, candidates = candidate_ids.shape
    capacity = layout.tokens.shape[1]
    if capacity != 15 or sorted_values.shape[-1] != 64:
        raise ValueError("History frontier requires strict N15, C15 and shared Top64")
    if tables.dtype != torch.int32 or tables.shape[1:] != (TABLE_CAPACITY, ENTRY_WIDTH):
        raise ValueError("Exact request-local history table shape/dtype mismatch")
    if all_token_ids.ndim != 2 or all_token_ids.shape[1] < MAX_CONTEXT:
        raise ValueError("Committed history must provide the supported 2048-token context")
    if request_slots.numel() != requests or roots.numel() != requests:
        raise ValueError("Request/root ownership shape mismatch")
    if metrics.shape != (tables.shape[0], 13) or metrics.dtype != torch.int32:
        raise ValueError("Direct selector requires its own13 explicit cost counters")
    _build_history_frontier_kernel[(requests,)](
        candidate_ids,
        sorted_values,
        sorted_slots,
        layout.tokens,
        layout.depths,
        layout.parents,
        layout.num_nodes,
        layout.visibility.view(torch.int8),
        layout.first_child,
        layout.next_sibling,
        tables,
        last_positions,
        all_token_ids,
        request_slots,
        root_positions,
        roots,
        prompt_lengths,
        metrics,
        15,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_values.shape[-1],
        32,
        triton.next_power_of_2(depth * candidates),
        15,
        capacity,
        triton.next_power_of_2(capacity),
        False,
        all_token_ids.stride(0),
        all_token_ids.stride(1),
        root_position_stride,
        roots.stride(0),
        tables.shape[0],
        core,
        enable_auto_bind_sub_block=False,
    )
    return layout
