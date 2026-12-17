# SPDX-License-Identifier: Apache-2.0
"""DEV strict N24 native core18 plus direct exact-history tail6.

A distinct enumerator uses the already-computed full conditional Top64 row
and explicitly tracks selected child ranks per parent. Native heads skip
previously selected direct children. All64-row probes, index operations and
skip loops remain inside the device build. No Target labels or readback.
Metrics5/6 mean history choices/direct-ahead choices, not paid blocks.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import _queue_advance, _queue_head
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import _add_edge

from .history_index import _lookup_suffix, _prompt_suffix, _update_index
from .history_index_layout import ENTRY_WIDTH, MAX_CONTEXT, TABLE_CAPACITY

CONTEXT_LIMIT = tl.constexpr(MAX_CONTEXT)
INDEX_STRIDE = tl.constexpr(TABLE_CAPACITY * ENTRY_WIDTH)


@triton.jit
def _history_offer(
    ids, values, slots, follower, row, parent_prefix, remaining, D: tl.constexpr, C: tl.constexpr, K: tl.constexpr
):
    depth = row // (C * K)
    rank = tl.arange(0, 64)
    valid = (depth < D) & (follower >= 0) & (rank < remaining) & (rank < K - row % K)
    safe_row = tl.minimum(row, D * C * K - 1)
    candidate_slot = tl.load(slots + safe_row + rank, valid, other=0).to(tl.int32)
    token = tl.load(ids + tl.minimum(depth, D - 1) * C + candidate_slot, valid, other=-2)
    ordinal = tl.min(tl.where(valid & (token == follower), rank, K), 0)
    found = (depth < D) & (follower >= 0) & (ordinal < remaining)
    edge = tl.load(values + safe_row + tl.minimum(ordinal, K - 1), found, other=0.0)
    endpoint = _add_edge(parent_prefix, edge)
    candidate_probes = tl.sum(valid.to(tl.int32), 0)
    return (
        tl.where(found, row + ordinal, -1),
        tl.where(found, endpoint, -float("inf")),
        candidate_probes,
        found.to(tl.int32),
    )


@triton.jit(do_not_specialize=["budget", "token_stride"])
def _build_history_frontier_kernel(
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
    history_tables,
    index_positions,
    all_token_ids,
    request_slots,
    root_positions,
    roots,
    prompt_lengths,
    metrics,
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
    HISTORY_ROW_STRIDE: tl.constexpr,
    HISTORY_TOKEN_STRIDE: tl.constexpr,
    ROOT_POSITION_STRIDE: tl.constexpr,
    ROOT_TOKEN_STRIDE: tl.constexpr,
    MAX_REQUESTS: tl.constexpr,
    CORE: tl.constexpr,
    GATED: tl.constexpr = False,
):
    req = tl.program_id(0)
    ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH
    values += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    slot_ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    raw_slot = tl.load(request_slots + req).to(tl.int32)
    owner = tl.minimum(tl.maximum(raw_slot, 0), MAX_REQUESTS - 1)
    table = history_tables + owner * INDEX_STRIDE
    history = all_token_ids + owner * HISTORY_ROW_STRIDE
    position = tl.load(root_positions + req * ROOT_POSITION_STRIDE).to(tl.int32)
    root = tl.load(roots + req * ROOT_TOKEN_STRIDE).to(tl.int32)
    last = tl.load(index_positions + owner)
    prompt_len = tl.load(prompt_lengths + owner).to(tl.int32)
    enabled = (
        (raw_slot == owner)
        & (position >= 0)
        & (position < CONTEXT_LIMIT)
        & (last >= prompt_len - 1)
        & (last <= position)
        & (prompt_len > 0)
    )
    update_probes = tl.full((), 0, tl.int32)
    lookup_probes = tl.full((), 0, tl.int32)
    candidate_probes = tl.full((), 0, tl.int32)
    history_choices = tl.full((), 0, tl.int32)
    direct_ahead = tl.full((), 0, tl.int32)
    offer_duplicate_checks = tl.full((), 0, tl.int32)
    native_bitmap_checks = tl.full((), 0, tl.int32)
    native_skipped = tl.full((), 0, tl.int32)
    next_edge_reads = tl.full((), 0, tl.int32)
    endpoint_edge_reads = tl.full((), 0, tl.int32)
    # Prompt mode uses the admission snapshot throughout this slot generation.
    # Query suffixes still include committed output, the live root and the path.
    if not GATED:
        if enabled:
            update_probes = _update_index(table, history, position, root, last, HISTORY_TOKEN_STRIDE)
            tl.store(index_positions + owner, position)
    lane = tl.arange(0, LANES)
    word = tl.arange(0, LANES // 32)
    pending = tl.where(lane == 0, _add_edge(0.0, tl.load(values)), -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    first = tl.full((LANES,), -1, tl.int32)
    descriptor = tl.full((LANES,), 0, tl.int32)
    masks = tl.full((LANES // 32, LANES), 0, tl.uint32)
    level_counts = tl.full((LANES,), 0, tl.int32)
    # Full-key lookup uses the actual root separately; its staging cell may
    # not yet contain it. The index never includes an unobserved follower.
    b0 = tl.load(history + tl.maximum(position - 4, 0) * HISTORY_TOKEN_STRIDE, enabled & (position >= 4), other=-1).to(
        tl.int32
    )
    b1 = tl.load(history + tl.maximum(position - 3, 0) * HISTORY_TOKEN_STRIDE, enabled & (position >= 3), other=-1).to(
        tl.int32
    )
    b2 = tl.load(history + tl.maximum(position - 2, 0) * HISTORY_TOKEN_STRIDE, enabled & (position >= 2), other=-1).to(
        tl.int32
    )
    b3 = tl.load(history + tl.maximum(position - 1, 0) * HISTORY_TOKEN_STRIDE, enabled & (position >= 1), other=-1).to(
        tl.int32
    )
    b4 = root
    base_len = tl.minimum(position + 1, 5)
    s0 = tl.where(lane == 0, b0, -1)
    s1 = tl.where(lane == 0, b1, -1)
    s2 = tl.where(lane == 0, b2, -1)
    s3 = tl.where(lane == 0, b3, -1)
    s4 = tl.where(lane == 0, b4, -1)
    lengths = tl.where(lane == 0, base_len, 0)
    offer_cursor = tl.full((LANES,), -1, tl.int32)
    offer_score = tl.full((LANES,), -float("inf"), tl.float32)
    offer_n = tl.full((LANES,), 0, tl.int32)
    offer_token = tl.full((LANES,), -1, tl.int32)
    if enabled:
        if GATED:
            ot, on, end, lp = _prompt_suffix(table, b0, b1, b2, b3, b4, base_len)
            ot = tl.where(end >= 0, ot, -1)
        else:
            ot, on, end, lp = _lookup_suffix(table, b0, b1, b2, b3, b4, base_len)
        offer_token = tl.where(lane == 0, ot, offer_token)
        offer_n = tl.where(lane == 0, on, offer_n)
        lookup_probes += lp
    selected_low = tl.full((LANES,), 0, tl.uint32)
    selected_high = tl.full((LANES,), 0, tl.uint32)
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
        if enabled & (node > CORE):
            if node == CORE + 1:
                # Keep the already-qualified scalar parent extraction and 1D
                # child gather. A prior 2D gather candidate hit an AIVec GM
                # address exception before producing any verifiable result.
                # This policy has its own direct-child cache and all64
                # conditional candidates are actually available and scored.
                for initial_parent in tl.range(0, CORE + 1):
                    initial_own = lane == initial_parent
                    initial_pending = tl.sum(tl.where(initial_own, pending, 0.0), 0)
                    initial_follower = tl.sum(tl.where(initial_own, offer_token, 0), 0)
                    if (initial_pending > -float("inf")) & (initial_follower >= 0):
                        initial_cursor = tl.sum(tl.where(initial_own, cursors, 0), 0)
                        initial_prefix = tl.sum(tl.where(initial_own, prefixes, 0.0), 0)
                        oc, os, cp, er = _history_offer(
                            ids,
                            values,
                            slot_ids,
                            initial_follower,
                            initial_cursor,
                            initial_prefix,
                            NUM_SORTED_CHILDREN - initial_cursor % NUM_SORTED_CHILDREN,
                            DRAFT_DEPTH,
                            NUM_CANDIDATES_PER_DEPTH,
                            NUM_SORTED_CHILDREN,
                        )
                        offer_cursor = tl.where(initial_own, oc, offer_cursor)
                        offer_score = tl.where(initial_own, os, offer_score)
                        candidate_probes += cp
                        endpoint_edge_reads += er
            offered_rank = offer_cursor % NUM_SORTED_CHILDREN
            selected_word = tl.where(offered_rank < 32, selected_low, selected_high)
            already_selected = (selected_word >> (offered_rank % 32)) & 1
            offer_duplicate_checks += tl.sum(
                ((lane < node) & (offer_cursor >= cursors) & (offer_n > 0)).to(tl.int32), 0
            )
            fits = (
                (lane < node)
                & (pending > -float("inf"))
                & (offer_cursor >= cursors)
                & (offer_n > 0)
                & (already_selected == 0)
            )
            n_max = tl.max(tl.where(fits, offer_n, 0), 0)
            fits = fits & (offer_n == n_max)
            score_max = tl.max(tl.where(fits, offer_score, -float("inf")), 0)
            fits = fits & (offer_score == score_max)
            chosen = tl.min(tl.where(fits, lane, LANES), 0)
            if chosen < LANES:
                own_direct = lane == chosen
                old_cursor = tl.sum(tl.where(own_direct, cursors, 0), 0)
                best = tl.sum(tl.where(own_direct, offer_score, 0.0), 0)
                parent = chosen
                cursor = tl.sum(tl.where(own_direct, offer_cursor, 0), 0)
                prefix = tl.sum(tl.where(own_direct, prefixes, 0.0), 0)
                depth = cursor // (NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN)
                history_choices += 1
                direct_ahead += (cursor > old_cursor).to(tl.int32)
        own = lane == parent
        slot = tl.load(slot_ids + cursor).to(tl.int32)
        if enabled & (node < budget) & (depth + 1 < DRAFT_DEPTH):
            token = tl.load(ids + depth * NUM_CANDIDATES_PER_DEPTH + slot).to(tl.int32)
            a0 = tl.sum(tl.where(own, s1, 0), 0)
            a1 = tl.sum(tl.where(own, s2, 0), 0)
            a2 = tl.sum(tl.where(own, s3, 0), 0)
            a3 = tl.sum(tl.where(own, s4, 0), 0)
            length = tl.minimum(tl.sum(tl.where(own, lengths, 0), 0) + 1, 5)
            child_row = ((depth + 1) * NUM_CANDIDATES_PER_DEPTH + slot) * NUM_SORTED_CHILDREN
            if GATED:
                ot, on, end, lp = _prompt_suffix(table, a0, a1, a2, a3, token, length)
                ot = tl.where(end >= 0, ot, -1)
            else:
                ot, on, end, lp = _lookup_suffix(table, a0, a1, a2, a3, token, length)
            s0 = tl.where(lane == node, a0, s0)
            s1 = tl.where(lane == node, a1, s1)
            s2 = tl.where(lane == node, a2, s2)
            s3 = tl.where(lane == node, a3, s3)
            s4 = tl.where(lane == node, token, s4)
            lengths = tl.where(lane == node, length, lengths)
            offer_token = tl.where(lane == node, ot, offer_token)
            offer_n = tl.where(lane == node, on, offer_n)
            lookup_probes += lp
            if node > CORE:
                oc, os, cp, er = _history_offer(
                    ids,
                    values,
                    slot_ids,
                    ot,
                    child_row,
                    best,
                    NUM_SORTED_CHILDREN,
                    DRAFT_DEPTH,
                    NUM_CANDIDATES_PER_DEPTH,
                    NUM_SORTED_CHILDREN,
                )
                offer_cursor = tl.where(lane == node, oc, offer_cursor)
                offer_score = tl.where(lane == node, os, offer_score)
                candidate_probes += cp
                endpoint_edge_reads += er
        # Selecting a later sibling does not consume earlier siblings. Keep
        # its parent frontier cursor and remember the selected rank so the
        # native ordered stream will explicitly skip it when reached.
        selected_rank = cursor % NUM_SORTED_CHILDREN
        selected_bit = tl.full((), 1, tl.uint32) << (selected_rank % 32)
        selected_low = tl.where(own & (selected_rank < 32), selected_low | selected_bit, selected_low)
        selected_high = tl.where(own & (selected_rank >= 32), selected_high | selected_bit, selected_high)
        native_cursor = tl.sum(tl.where(own, cursors, 0), 0)
        next_cursor = native_cursor + (cursor == native_cursor).to(tl.int32)
        row_end = native_cursor - native_cursor % NUM_SORTED_CHILDREN + NUM_SORTED_CHILDREN
        low = tl.sum(tl.where(own, selected_low, 0), 0).to(tl.uint32)
        high = tl.sum(tl.where(own, selected_high, 0), 0).to(tl.uint32)
        next_word = tl.where(next_cursor % NUM_SORTED_CHILDREN < 32, low, high)
        next_selected = (next_word >> (next_cursor % 32)) & 1
        native_bitmap_checks += 1
        while (next_cursor < row_end) & (next_selected != 0):
            next_cursor += 1
            native_skipped += 1
            native_bitmap_checks += 1
            next_word = tl.where(next_cursor % NUM_SORTED_CHILDREN < 32, low, high)
            next_selected = (next_word >> (next_cursor % 32)) & 1
        next_valid = next_cursor < row_end
        next_edge = tl.load(
            values + tl.minimum(next_cursor, DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1),
            next_valid,
            other=0.0,
        )
        next_edge_reads += next_valid.to(tl.int32)
        next_score = tl.where(next_valid, _add_edge(prefix, next_edge), -float("inf"))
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
        pending = tl.where(own, next_score, pending)
        cursors = tl.where(own, next_cursor, cursors)
        previous = tl.sum(tl.where(own, first, 0), 0)
        first = tl.where(own, node, first)
        record = depth * NUM_CANDIDATES_PER_DEPTH + slot + ID_BLOCK * (parent + LANES * (previous + 1))
        descriptor = tl.where(lane == node - 1, record, descriptor)
        inherited = tl.sum(tl.where(lane[None, :] + 1 == parent, masks, 0), 1).to(tl.uint32)
        bit = tl.full((), 1, tl.uint32) << ((node - 1) % 32)
        visible = inherited | tl.where(word == (node - 1) // 32, bit, 0)
        masks = tl.where(lane[None, :] == node - 1, visible[:, None], masks)
    # Counts belong to this slot generation and are read only at drain.
    m = metrics + owner * 13
    valid = enabled
    if GATED:
        # Mixed batch: -2 is reserved for a live, intentionally unindexed generation.
        skipped = (last == -2) & (raw_slot == owner) & (prompt_len > 0)
        valid = enabled | (skipped & (position >= 0) & (position < CONTEXT_LIMIT))
    tl.store(m, tl.load(m) | (~valid).to(tl.int32))
    tl.store(m + 1, tl.load(m + 1) + 1)
    tl.store(m + 2, tl.load(m + 2) + update_probes)
    tl.store(m + 3, tl.load(m + 3) + lookup_probes)
    tl.store(m + 4, tl.load(m + 4) + candidate_probes)
    tl.store(m + 5, tl.load(m + 5) + history_choices)
    tl.store(m + 6, tl.load(m + 6) + direct_ahead)
    tl.store(m + 7, tl.load(m + 7) + budget)
    tl.store(m + 8, tl.load(m + 8) + offer_duplicate_checks)
    tl.store(m + 9, tl.load(m + 9) + native_bitmap_checks)
    tl.store(m + 10, tl.load(m + 10) + native_skipped)
    tl.store(m + 11, tl.load(m + 11) + next_edge_reads)
    tl.store(m + 12, tl.load(m + 12) + endpoint_edge_reads)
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


def build_history_frontier(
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
    core=18,
):
    from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import _validate_inputs

    if core != 18:
        raise ValueError("Only frozen core18/tail6 is implemented")
    _validate_inputs(candidate_ids, sorted_values, sorted_slots, layout, 24, allow_continuous_budget=True)
    requests, depth, candidates = candidate_ids.shape
    capacity = layout.tokens.shape[1]
    if capacity not in (24, 48) or sorted_values.shape[-1] != 64:
        raise ValueError("History frontier requires strict N24, C24/C48 and shared Top64")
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
        24,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_values.shape[-1],
        32,
        triton.next_power_of_2(depth * candidates),
        24,
        capacity,
        triton.next_power_of_2(capacity),
        capacity != 24,
        all_token_ids.stride(0),
        all_token_ids.stride(1),
        root_position_stride,
        roots.stride(0),
        tables.shape[0],
        core,
        enable_auto_bind_sub_block=False,
    )
    return layout
