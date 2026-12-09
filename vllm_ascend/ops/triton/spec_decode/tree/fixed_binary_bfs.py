# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental fixed binary BFS into C48; direct N15/24 construction."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import _validate_inputs
from vllm_ascend.worker.v2.spec_decode.tree.binary_template import binary_template
from vllm_ascend.worker.v2.spec_decode.tree.calibration_profile import tree_backend


@triton.jit(do_not_specialize=["budget"])
def _build_fixed_binary_bfs_kernel(
    ids,
    child_slots,
    template_depths,
    template_parents,
    template_visibility,
    template_first,
    template_sibling,
    tokens,
    depths,
    parents,
    num_nodes,
    visibility,
    first_child,
    next_sibling,
    budget,
    TOKEN_STRIDE: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    node = lane + 1
    depth = tl.load(template_depths + lane, lane < C, other=0)
    parent = tl.load(template_parents + lane, lane < C, other=-1)
    valid = (lane < C) & (depth > 0)
    selected = tl.full((BLOCK,), 0, tl.int32)
    # C48 has at most five non-root levels. A parent's candidate slot is
    # available before its children, independently of request completion.
    for level in tl.static_range(1, 6):
        parent_slot = tl.gather(selected, tl.maximum(parent - 1, 0), 0)
        parent_slot = tl.where(parent == 0, 0, parent_slot)
        rank = tl.where(node % 2 == 1, 0, 1)
        offset = ((req * 15 + level - 1) * 64 + parent_slot) * 64 + rank
        own_level = valid & (depth == level)
        slot = tl.load(child_slots + offset, own_level, other=0).to(tl.int32)
        selected = tl.where(own_level, slot, selected)
    token_offset = (req * 15 + tl.maximum(depth - 1, 0)) * 64 + selected
    token = tl.load(ids + token_offset, valid, other=0)
    tl.store(tokens + req * TOKEN_STRIDE + lane, token, lane < C)
    tl.store(depths + req * C + lane, depth, lane < C)
    tl.store(parents + req * C + lane, parent, lane < C)
    tl.store(num_nodes + req, budget)
    first = tl.load(template_first + lane, lane <= C, other=-1)
    sibling = tl.load(template_sibling + lane, lane <= C, other=-1)
    tl.store(first_child + req * (C + 1) + lane, first, lane <= C)
    tl.store(next_sibling + req * (C + 1) + lane, sibling, lane <= C)
    mask = (lane[:, None] < C) & (lane[None, :] < C)
    offset = lane[:, None] * C + lane[None, :]
    visible = tl.load(template_visibility + offset, mask, other=0)
    tl.store(visibility + req * C * C + offset, visible, mask)


class FixedBinaryBFS:
    """Install immutable templates once, then choose candidate slots on device."""

    def __init__(self, capabilities, device):
        if capabilities != tree_backend("fixed_binary_bfs").capabilities(48):
            raise ValueError("Fixed binary BFS requires its own C48 capabilities")
        self.capabilities = capabilities
        self.templates = {}
        for budget in capabilities.budgets:
            if budget not in (15, 24):
                raise ValueError("Only N15/24 are enabled for binary BFS DEV")
            template = binary_template(budget, 48)
            self.templates[budget] = (
                torch.tensor(template.depths, dtype=torch.int32, device=device),
                torch.tensor(template.parents, dtype=torch.int32, device=device),
                torch.tensor(template.visibility, dtype=torch.int8, device=device),
                torch.tensor(template.first_child, dtype=torch.int32, device=device),
                torch.tensor(template.next_sibling, dtype=torch.int32, device=device),
            )

    def build(self, candidate_ids, sorted_scores, sorted_slots, layout, budget):
        self.capabilities.plan(budget)
        _validate_inputs(candidate_ids, sorted_scores, sorted_slots, layout, budget, allow_continuous_budget=True)
        if layout.tokens.shape[1] != self.capabilities.storage_capacity:
            raise ValueError("Binary BFS layout differs from initialized capacity")
        _build_fixed_binary_bfs_kernel[(candidate_ids.shape[0],)](
            candidate_ids,
            sorted_slots,
            *self.templates[budget],
            layout.tokens,
            layout.depths,
            layout.parents,
            layout.num_nodes,
            layout.visibility.view(torch.int8),
            layout.first_child,
            layout.next_sibling,
            budget,
            layout.tokens.stride(0),
            self.capabilities.storage_capacity,
            64,
            enable_auto_bind_sub_block=False,
        )
        return layout
