# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unqualified N15/C15 raw-score execution control for the shared frontier.

The selector keeps the original conditional scores and native child order.
Only the bounded physical width differs from the existing N24 wrapper. Host
metadata validation adds no tensor readback or synchronization.
"""

import torch
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import _validate_inputs
from vllm_ascend.ops.triton.spec_decode.tree.conditional_temperature import (
    _build_temperature_frontier_kernel,
)


def build_lean_execution_identity15(candidate_ids, sorted_values, sorted_slots, layout):
    """Build exactly 15 non-root nodes in C15 storage from common Top64 rows."""
    _validate_inputs(candidate_ids, sorted_values, sorted_slots, layout, 15)
    if layout.tokens.shape[1] != 15:
        raise ValueError("Execution identity15 supports strict N15/C15 only")
    requests, depth, candidates = candidate_ids.shape
    _build_temperature_frontier_kernel[(requests,)](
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
        15,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_values.shape[-1],
        32,
        triton.next_power_of_2(depth * candidates),
        15,
        15,
        16,
        False,
        1.0,
        11,
        False,
        enable_auto_bind_sub_block=False,
    )
    return layout
