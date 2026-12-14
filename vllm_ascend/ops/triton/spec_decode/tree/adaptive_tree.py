# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Best-first construction into a larger persistent tree buffer.

The search and padded writer are extracted from the qualified A26 prototype
(V36, commit 8758b2d6fb4b9918c760756fbabea6ba183e2fc1). The search still
uses the logical budget; unused storage, masks and links are cleared on every
build. No candidate scoring or Target verification is replaced here.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import _add_edge


@triton.jit
def _queue_head(
    pending,
    cursors,
    prefixes,
    level_counts,
    lane,
    C: tl.constexpr,
    K: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CHECK_WIDTH,
    AXIS: tl.constexpr,
    TERMINAL_ONLY: tl.constexpr,
    terminal_depth,
):
    """The native ordered child streams; lower parent lane wins a rounded tie."""
    available = pending
    levels = cursors // (C * K)
    if CHECK_WIDTH:
        full = tl.gather(level_counts, tl.minimum(levels, level_counts.shape[AXIS] - 1), AXIS) >= MAX_WIDTH
        available = tl.where(full, -float("inf"), available)
    if TERMINAL_ONLY:
        available = tl.where(levels + 1 == tl.expand_dims(terminal_depth, AXIS), available, -float("inf"))
    best = tl.max(available, AXIS)
    parent = tl.min(tl.where(available == tl.expand_dims(best, AXIS), lane, pending.shape[AXIS]), AXIS)
    if AXIS == 0:
        # Keep native's original scalar extraction and generated operation set.
        own = lane == parent
        cursor = tl.sum(tl.where(own, cursors, 0), 0)
        prefix = tl.sum(tl.where(own, prefixes, 0.0), 0)
    else:
        # The batched nested-loop state can be Ascend BlockData. Selecting a
        # whole [R,L] state with a nonsplat mask is unsupported; gather only
        # the already chosen parent cell, preserving its exact stored bits.
        index = tl.expand_dims(parent, AXIS)
        cursor = tl.sum(tl.gather(cursors, index, AXIS), AXIS)
        prefix = tl.sum(tl.gather(prefixes, index, AXIS), AXIS)
    return best, parent, cursor, prefix, cursor // (C * K)


@triton.jit
def _queue_advance(
    values,
    value_base,
    pending,
    cursors,
    prefixes,
    lane,
    best,
    parent,
    cursor,
    prefix,
    slot,
    depth,
    node,
    commit,
    D: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    AXIS: tl.constexpr,
    MAKE_CHILDREN: tl.constexpr,
):
    """Shared native sibling advance and child-stream insertion; no new sorting."""
    own = lane == tl.expand_dims(parent, AXIS)
    row = ((depth + 1) * C + slot) * K
    next_score = _add_edge(prefix, tl.load(values + value_base + tl.minimum(cursor + 1, D * C * K - 1)))
    child_score = _add_edge(best, tl.load(values + value_base + tl.minimum(row, D * C * K - 1)))
    next_score = tl.where(cursor % K < K - 1, next_score, -float("inf"))
    if MAKE_CHILDREN:
        child_score = tl.where(depth + 1 < D, child_score, -float("inf"))
    else:
        child_score = tl.full(best.shape, -float("inf"), tl.float32)
    inserted = lane == tl.expand_dims(node, AXIS)
    updated_pending = tl.where(
        inserted, tl.expand_dims(child_score, AXIS), tl.where(own, tl.expand_dims(next_score, AXIS), pending)
    )
    updated_cursors = tl.where(
        inserted, tl.expand_dims(row, AXIS), tl.where(own, tl.expand_dims(cursor + 1, AXIS), cursors)
    )
    updated_prefixes = tl.where(inserted, tl.expand_dims(best, AXIS), prefixes)
    commit = tl.expand_dims(commit, AXIS)
    return (
        tl.where(commit, updated_pending, pending),
        tl.where(commit, updated_cursors, cursors),
        tl.where(commit, updated_prefixes, prefixes),
    )


@triton.jit(do_not_specialize=["budget", "token_stride"])
def _build_tree_best_first_kernel(
    ids,
    values,
    slot_ids,
    out_tokens,
    out_depths,
    out_parents,
    out_num_nodes_ptr,
    out_visibility_ptr,
    out_first,
    out_sibling,
    budget,
    token_stride,
    DRAFT_DEPTH: tl.constexpr,
    NUM_CANDIDATES_PER_DEPTH: tl.constexpr,
    NUM_SORTED_CHILDREN: tl.constexpr,
    LANES: tl.constexpr,
    ID_BLOCK: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    STORAGE_CAPACITY: tl.constexpr,
    STORAGE_BLOCK: tl.constexpr,
    PADDED_STORAGE: tl.constexpr,
):
    req = tl.program_id(0)
    ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH
    values += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    slot_ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    lane = tl.arange(0, LANES)
    word = tl.arange(0, LANES // 32)
    pending = tl.where(lane == 0, _add_edge(0.0, tl.load(values)), -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    first = tl.full((LANES,), -1, tl.int32)
    descriptor = tl.full((LANES,), 0, tl.int32)
    masks = tl.full((LANES // 32, LANES), 0, tl.uint32)
    level_counts = tl.full((LANES,), 0, tl.int32)
    # Child row probabilities are sorted. Adding the same prefix preserves
    # this order. Rounded ties are resolved in favor of the earlier child.
    for node in tl.range(1, budget + 1):
        best, parent, cursor, prefix, depth = _queue_head(
            pending,
            cursors,
            prefixes,
            level_counts,
            lane,
            NUM_CANDIDATES_PER_DEPTH,
            NUM_SORTED_CHILDREN,
            MAX_WIDTH,
            budget > MAX_WIDTH,
            0,
            False,
            0,
        )
        own = lane == parent
        slot = tl.load(slot_ids + cursor).to(tl.int32)
        if budget > MAX_WIDTH:
            level_counts += (lane == depth).to(tl.int32)
        pending, cursors, prefixes = _queue_advance(
            values,
            0,
            pending,
            cursors,
            prefixes,
            lane,
            best,
            parent,
            cursor,
            prefix,
            slot,
            depth,
            node,
            True,
            DRAFT_DEPTH,
            NUM_CANDIDATES_PER_DEPTH,
            NUM_SORTED_CHILDREN,
            0,
            True,
        )
        previous = tl.sum(tl.where(own, first, 0), 0)
        first = tl.where(own, node, first)
        # Parent IDs use the lane capacity as their radix. The final node
        # never becomes a parent, even when its ID equals LANES.
        record = depth * NUM_CANDIDATES_PER_DEPTH + slot + ID_BLOCK * (parent + LANES * (previous + 1))
        descriptor = tl.where(lane == node - 1, record, descriptor)
        inherited = tl.sum(tl.where(lane[None, :] + 1 == parent, masks, 0), 1).to(tl.uint32)
        bit = tl.full((), 1, tl.uint32) << ((node - 1) % 32)
        visible = inherited | tl.where(word == (node - 1) // 32, bit, 0)
        masks = tl.where(lane[None, :] == node - 1, visible[:, None], masks)

    token_index = descriptor % ID_BLOCK
    all_tokens = tl.arange(0, ID_BLOCK)
    ids_ub = tl.load(ids + all_tokens, all_tokens < DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH, other=0).to(tl.int32)
    tl.store(out_num_nodes_ptr + req, budget)
    if not PADDED_STORAGE:
        # The original same-budget native writer, including its original
        # search lane count. Storage-only expansion uses the branch below.
        valid = lane < budget
        tl.store(out_tokens + req * token_stride + lane, tl.gather(ids_ub, token_index, 0), valid)
        tl.store(out_depths + req * budget + lane, token_index // NUM_CANDIDATES_PER_DEPTH + 1, valid)
        tl.store(out_parents + req * budget + lane, descriptor // ID_BLOCK % LANES, valid)
        out_first += req * (budget + 1)
        out_sibling += req * (budget + 1)
        tl.store(out_first + lane, first, valid)
        tl.store(out_first + budget, -1)
        sibling = descriptor // (ID_BLOCK * LANES) - 1
        tl.store(out_sibling + lane, tl.where(lane == 0, -1, tl.gather(sibling, tl.maximum(lane - 1, 0), 0)), valid)
        tl.store(out_sibling + budget, tl.sum(tl.where(lane == budget - 1, sibling, 0), 0))
        bits = tl.arange(0, 32)
        for w in tl.static_range(LANES // 32):
            columns = w * 32 + bits
            mask_word = tl.sum(tl.where(word[:, None] == w, masks, 0), 0).to(tl.uint32)
            visibility = (mask_word[:, None] >> bits[None, :]) & 1
            tl.store(
                out_visibility_ptr + (req * budget + lane[:, None]) * budget + columns[None, :],
                visibility,
                valid[:, None] & (columns[None, :] < budget),
            )
    else:
        # Search still uses logical-B lanes and the original per-request grid.
        # Only publication expands to capacity C; all unused cells are reset.
        pad = tl.arange(0, STORAGE_BLOCK)
        source = tl.minimum(pad, LANES - 1)
        padded_index = tl.gather(token_index, source, 0)
        valid = pad < budget
        tl.store(
            out_tokens + req * token_stride + pad,
            tl.where(valid, tl.gather(ids_ub, padded_index, 0), 0),
            pad < STORAGE_CAPACITY,
        )
        tl.store(
            out_depths + req * STORAGE_CAPACITY + pad,
            tl.where(valid, padded_index // NUM_CANDIDATES_PER_DEPTH + 1, 0),
            pad < STORAGE_CAPACITY,
        )
        parent = tl.gather(descriptor // ID_BLOCK % LANES, source, 0)
        tl.store(out_parents + req * STORAGE_CAPACITY + pad, tl.where(valid, parent, 0), pad < STORAGE_CAPACITY)
        out_first += req * (STORAGE_CAPACITY + 1)
        out_sibling += req * (STORAGE_CAPACITY + 1)
        padded_first = tl.gather(first, source, 0)
        tl.store(out_first + pad, tl.where((pad <= budget) & (pad < LANES), padded_first, -1), pad < STORAGE_CAPACITY)
        tl.store(out_first + STORAGE_CAPACITY, -1)
        sibling = descriptor // (ID_BLOCK * LANES) - 1
        previous = tl.gather(sibling, tl.minimum(tl.maximum(pad - 1, 0), LANES - 1), 0)
        tl.store(out_sibling + pad, tl.where((pad > 0) & (pad <= budget), previous, -1), pad < STORAGE_CAPACITY)
        tl.store(out_sibling + STORAGE_CAPACITY, -1)
        bits = tl.arange(0, 32)
        for w in tl.static_range(STORAGE_BLOCK // 32):
            columns = w * 32 + bits
            mask_word = tl.sum(tl.where(word[:, None] == w, masks, 0), 0).to(tl.uint32)
            padded_mask = tl.gather(mask_word, source, 0)
            visibility = (padded_mask[:, None] >> bits[None, :]) & 1
            visibility = tl.where(valid[:, None] & (columns[None, :] < budget), visibility, 0)
            tl.store(
                out_visibility_ptr + (req * STORAGE_CAPACITY + pad[:, None]) * STORAGE_CAPACITY + columns[None, :],
                visibility,
                (pad[:, None] < STORAGE_CAPACITY) & (columns[None, :] < STORAGE_CAPACITY),
            )


def build_tree_from_sorted_child_scores(
    candidate_token_ids,
    sorted_child_log_probs,
    sorted_child_candidate_slots,
    layout,
    *,
    max_width=None,
    selection_budget=None,
    allow_continuous_budget=False,
    capabilities=None,
):
    requests, depth, candidates = candidate_token_ids.shape
    capacity = layout.tokens.shape[1]
    if selection_budget is not None and (type(selection_budget) is not int or not 1 <= selection_budget <= capacity):
        raise ValueError("selection_budget must be an integer in [1, storage capacity]")
    budget = capacity if selection_budget is None else selection_budget
    small = False
    if selection_budget is not None:
        small = _validate_inputs(
            candidate_token_ids,
            sorted_child_log_probs,
            sorted_child_candidate_slots,
            layout,
            budget,
            allow_continuous_budget=allow_continuous_budget,
            capabilities=capabilities,
        )
        if sorted_child_log_probs.shape[-1] < min(budget, candidates):
            raise ValueError("native sorted child rows must retain at least the logical budget")
    _build_tree_best_first_kernel[(requests,)](
        candidate_token_ids,
        sorted_child_log_probs,
        sorted_child_candidate_slots,
        layout.tokens,
        layout.depths,
        layout.parents,
        layout.num_nodes,
        layout.visibility.view(torch.int8),
        layout.first_child,
        layout.next_sibling,
        budget,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_child_log_probs.shape[-1],
        max(32, triton.next_power_of_2(budget)),
        triton.next_power_of_2(depth * candidates),
        budget if max_width is None else max_width,
        capacity,
        max(32, triton.next_power_of_2(capacity)) if small else triton.next_power_of_2(capacity),
        budget != capacity,
        enable_auto_bind_sub_block=False,
    )
    return layout


def _validate_inputs(ids, values, slots, layout, budget, *, allow_continuous_budget=False, capabilities=None):
    """Validate host metadata only, without reading any device content."""
    if ids.ndim != 3 or ids.shape[1:] != (15, 64) or not 1 <= ids.shape[0] <= 8:
        raise ValueError("AMTB requires an H15/Pool64 proposal with 1..8 requests")
    rows = ids.shape[0]
    capacity = layout.tokens.shape[1]
    small = capabilities is not None and getattr(capabilities, "backend", None) in (
        "dflash2-megatree-top32-c15-7-15-v1",
        "dflash2-megatree-top32-c15-start15-pack64-v2",
    )
    if small and (
        not allow_continuous_budget
        or budget not in (7, 15)
        or capacity != 15
        or capabilities.budgets != (7, 15)
        or capabilities.storage_capacity != 15
        or capabilities.child_topk != 32
        or capabilities.candidate_pool != 64
        or capabilities.horizon != 15
        or capabilities.max_requests != 8
    ):
        raise ValueError("Small C15 builder contract differs from its explicit capability")
    intermediate = allow_continuous_budget is True and (budget, capacity) == (24, 48)
    if (
        not small
        and not intermediate
        and (budget, capacity) != (24, 24)
        and (budget not in (15, 32, 48) or capacity not in (15, 32, 48) or budget > capacity)
    ):
        raise ValueError("Unsupported logical budget or tree storage capacity")
    if ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous():
        raise ValueError("Candidate IDs must be contiguous integers")
    if values.shape != (rows, 15, 64, 32 if small else 64) or slots.shape != values.shape:
        raise ValueError("AMTB requires its declared common TopK sorted child streams")
    if values.dtype != torch.float32 or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Sorted scores must be FP32 and child slots integer")
    if not values.is_contiguous() or not slots.is_contiguous():
        raise ValueError("Sorted child streams must be contiguous")
    tensors = [ids, values, slots]
    for field, shape, dtype in (
        ("tokens", (rows, capacity), torch.int64),
        ("depths", (rows, capacity), torch.int32),
        ("parents", (rows, capacity), torch.int32),
        ("num_nodes", (rows,), torch.int32),
        ("visibility", (rows, capacity, capacity), torch.bool),
        ("first_child", (rows, capacity + 1), torch.int32),
        ("next_sibling", (rows, capacity + 1), torch.int32),
    ):
        tensor = getattr(layout, field)
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Invalid AMTB layout.{field} shape or dtype")
        if field == "tokens":
            if tensor.stride(1) != 1 or tensor.stride(0) < capacity:
                raise ValueError("Tree token rows must not overlap")
        elif not tensor.is_contiguous():
            raise ValueError(f"AMTB layout.{field} must be contiguous")
        tensors.append(tensor)
    if any(t.device != ids.device for t in tensors):
        raise ValueError("AMTB tensors must share one device")
    if len({t.data_ptr() for t in tensors}) != len(tensors):
        raise ValueError("AMTB input and output buffers must not alias")
    return small
