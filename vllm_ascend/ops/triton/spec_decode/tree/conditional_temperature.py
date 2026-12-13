# SPDX-License-Identifier: Apache-2.0
"""Frozen DEV-only N24 conditional-temperature frontier. Not yet qualified.

Core18 uses untouched native raw FP32 keys; tail6 uses a separate calibrated
path. Each original sorted child cursor advances by one. Top64 row mass is
preserved; no history, Target label, sibling jump, host readback or extra kernel.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import (
    _queue_head,
    _validate_inputs,
    build_tree_from_sorted_child_scores,
)
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import _add_edge

FROZEN_BETA = 0.642003059387207
FROZEN_CORE = 18


@triton.jit
def _row_masses(values, row, BETA: tl.constexpr):
    rank = tl.arange(0, 64)
    original = tl.load(values + row + rank).to(tl.float32)
    scaled = (original * BETA).to(tl.float32)
    maximum = tl.max(original, 0)
    scaled_maximum = tl.max(scaled, 0)
    mass = (maximum + tl.log(tl.sum(tl.exp(original - maximum), 0))).to(tl.float32)
    scaled_mass = (scaled_maximum + tl.log(tl.sum(tl.exp(scaled - scaled_maximum), 0))).to(tl.float32)
    return mass, scaled_mass


@triton.jit
def _temperature_edge(edge, mass, scaled_mass, BETA: tl.constexpr):
    scaled = (edge * BETA).to(tl.float32)
    shifted = (mass + scaled).to(tl.float32)
    return (shifted - scaled_mass).to(tl.float32)


@triton.jit(do_not_specialize=["budget", "token_stride"])
def _build_temperature_frontier_kernel(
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
    BETA: tl.constexpr,
    CORE: tl.constexpr,
    CALIBRATE: tl.constexpr,
):
    req = tl.program_id(0)
    ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH
    values += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    slot_ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    lane = tl.arange(0, LANES)
    word = tl.arange(0, LANES // 32)
    edge = tl.load(values)
    pending = tl.where(lane == 0, _add_edge(0.0, edge), -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    first = tl.full((LANES,), -1, tl.int32)
    descriptor = tl.full((LANES,), 0, tl.int32)
    masks = tl.full((LANES // 32, LANES), 0, tl.uint32)
    level_counts = tl.full((LANES,), 0, tl.int32)
    if CALIBRATE:
        root_mass, root_scaled_mass = _row_masses(values, 0, BETA)
        masses = tl.where(lane == 0, root_mass, 0.0)
        scaled_masses = tl.where(lane == 0, root_scaled_mass, 0.0)
        calibrated_prefixes = tl.full((LANES,), 0.0, tl.float32)
        root_edge = _temperature_edge(edge, root_mass, root_scaled_mass, BETA)
        calibrated_pending = tl.where(lane == 0, _add_edge(0.0, root_edge), -float("inf"))
    for node in tl.range(1, budget + 1):
        if not CALIBRATE or node <= CORE:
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
        else:
            available = calibrated_pending
            if budget > MAX_WIDTH:
                levels = cursors // (NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN)
                full = tl.gather(level_counts, tl.minimum(levels, LANES - 1), 0) >= MAX_WIDTH
                available = tl.where(full, -float("inf"), available)
            key = tl.max(available, 0)
            raw_tie = tl.max(tl.where(available == key, pending, -float("inf")), 0)
            parent = tl.min(tl.where((available == key) & (pending == raw_tie), lane, LANES), 0)
            own = lane == parent
            cursor = tl.sum(tl.where(own, cursors, 0), 0)
            prefix = tl.sum(tl.where(own, prefixes, 0.0), 0)
            best = tl.sum(tl.where(own, pending, 0.0), 0)
            depth = cursor // (NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN)
        own = lane == parent
        if CALIBRATE:
            calibrated_best = tl.sum(tl.where(own, calibrated_pending, 0.0), 0)
            calibrated_prefix = tl.sum(tl.where(own, calibrated_prefixes, 0.0), 0)
            parent_mass = tl.sum(tl.where(own, masses, 0.0), 0)
            parent_scaled_mass = tl.sum(tl.where(own, scaled_masses, 0.0), 0)
        slot = tl.load(slot_ids + cursor).to(tl.int32)
        child_row = ((depth + 1) * NUM_CANDIDATES_PER_DEPTH + slot) * NUM_SORTED_CHILDREN
        bound = DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1
        next_edge = tl.load(values + tl.minimum(cursor + 1, bound))
        child_edge = tl.load(values + tl.minimum(child_row, bound))
        next_score = _add_edge(prefix, next_edge)
        child_score = _add_edge(best, child_edge)
        next_valid = cursor % NUM_SORTED_CHILDREN < NUM_SORTED_CHILDREN - 1
        next_score = tl.where(next_valid, next_score, -float("inf"))
        child_score = tl.where(depth + 1 < DRAFT_DEPTH, child_score, -float("inf"))
        if CALIBRATE:
            child_valid = (depth + 1 < DRAFT_DEPTH) & (node < budget)
            next_calibrated = _add_edge(
                calibrated_prefix,
                _temperature_edge(next_edge, parent_mass, parent_scaled_mass, BETA),
            )
            next_calibrated = tl.where(next_valid, next_calibrated, -float("inf"))
            child_mass = tl.full((), 0.0, tl.float32)
            child_scaled_mass = tl.full((), 0.0, tl.float32)
            child_calibrated = tl.full((), -float("inf"), tl.float32)
            if child_valid:
                child_mass, child_scaled_mass = _row_masses(values, child_row, BETA)
                child_calibrated = _add_edge(
                    calibrated_best,
                    _temperature_edge(child_edge, child_mass, child_scaled_mass, BETA),
                )
        if budget > MAX_WIDTH:
            level_counts += (lane == depth).to(tl.int32)
        inserted = lane == node
        pending = tl.where(inserted, child_score, tl.where(own, next_score, pending))
        cursors = tl.where(inserted, child_row, tl.where(own, cursor + 1, cursors))
        prefixes = tl.where(inserted, best, prefixes)
        if CALIBRATE:
            calibrated_pending = tl.where(
                inserted, child_calibrated, tl.where(own, next_calibrated, calibrated_pending)
            )
            calibrated_prefixes = tl.where(inserted, calibrated_best, calibrated_prefixes)
            masses = tl.where(inserted, child_mass, masses)
            scaled_masses = tl.where(inserted, child_scaled_mass, scaled_masses)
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


def build_temperature_frontier(candidate_ids, sorted_values, sorted_slots, layout, *, beta=FROZEN_BETA):
    """Metadata-only checks; beta1 delegates to the original deployable native."""
    if type(beta) is not float or beta not in (FROZEN_BETA, 1.0):
        raise ValueError("Only the frozen fitted beta and native identity are available")
    _validate_inputs(candidate_ids, sorted_values, sorted_slots, layout, 24, allow_continuous_budget=True)
    if layout.tokens.shape[1] != 24:
        raise ValueError("Conditional-temperature v1 supports strict N24/C24 only")
    if beta == 1.0:
        return build_tree_from_sorted_child_scores(
            candidate_ids,
            sorted_values,
            sorted_slots,
            layout,
            selection_budget=24,
            allow_continuous_budget=True,
        )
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
        24,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_values.shape[-1],
        32,
        triton.next_power_of_2(depth * candidates),
        24,
        24,
        32,
        False,
        beta,
        FROZEN_CORE,
        True,
        enable_auto_bind_sub_block=False,
    )
    return layout


def build_lean_execution_identity(candidate_ids, sorted_values, sorted_slots, layout):
    """Engineering control: same fused kernel, compile-time no LSE/history work.

    This is distinct from beta1's auxiliary delegation to the original native.
    Do not dispatch E0 until T1 full wall advances and attribution requires it.
    """
    _validate_inputs(candidate_ids, sorted_values, sorted_slots, layout, 24, allow_continuous_budget=True)
    if layout.tokens.shape[1] != 24:
        raise ValueError("Lean execution identity supports strict N24/C24 only")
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
        24,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_values.shape[-1],
        32,
        triton.next_power_of_2(depth * candidates),
        24,
        24,
        32,
        False,
        1.0,
        FROZEN_CORE,
        False,
        enable_auto_bind_sub_block=False,
    )
    return layout
