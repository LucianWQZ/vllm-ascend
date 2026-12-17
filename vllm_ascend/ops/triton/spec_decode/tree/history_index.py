# SPDX-License-Identifier: Apache-2.0
"""Exact single-owner device update/lookup for committed-prefix n3/n4/n5 and immutable prompt pairs.

No atomics, host token readback or cross-request corpus. Each program owns a
request table. Followers are inserted in committed order, and complete keys
are compared on every hash collision. Scratch is 512KiB per native slot.
"""

import torch
from vllm.triton_utils import tl, triton

from .history_index_layout import ENTRY_WIDTH, MAX_CONTEXT, TABLE_CAPACITY

INDEX_CAPACITY = tl.constexpr(TABLE_CAPACITY)
ENTRY_WORDS = tl.constexpr(ENTRY_WIDTH)
CONTEXT_LIMIT = tl.constexpr(MAX_CONTEXT)


@triton.jit
def _hash_key(s0, s1, s2, s3, s4, n, PAIR: tl.constexpr = False):
    h = tl.full((), 2166136261, tl.uint32)
    if n == 5:
        h = (h ^ s0.to(tl.uint32)) * 16777619
    if n >= 4:
        h = (h ^ s1.to(tl.uint32)) * 16777619
    if not PAIR:
        h = (h ^ s2.to(tl.uint32)) * 16777619
    h = (h ^ s3.to(tl.uint32)) * 16777619
    h = (h ^ s4.to(tl.uint32)) * 16777619
    return h


@triton.jit
def _find_key(table, s0, s1, s2, s3, s4, n, PAIR: tl.constexpr = False):
    slot = (_hash_key(s0, s1, s2, s3, s4, n, PAIR) & (INDEX_CAPACITY - 1)).to(tl.int32)
    k0 = tl.where(n == 5, s0, -1)
    k1 = tl.where(n >= 4, s1, -1)
    length = tl.load(table + slot * ENTRY_WORDS)
    same = (
        (length == n)
        & ((tl.load(table + slot * ENTRY_WORDS + 1) == k0) | PAIR)
        & ((tl.load(table + slot * ENTRY_WORDS + 2) == k1) | PAIR)
        & ((tl.load(table + slot * ENTRY_WORDS + 3) == s2) | PAIR)
        & (tl.load(table + slot * ENTRY_WORDS + 4) == s3)
        & (tl.load(table + slot * ENTRY_WORDS + 5) == s4)
    )
    probes = tl.full((), 1, tl.int32)
    while (length != 0) & (~same) & (probes < INDEX_CAPACITY):
        slot = (slot + 1) & (INDEX_CAPACITY - 1)
        length = tl.load(table + slot * ENTRY_WORDS)
        same = (
            (length == n)
            & ((tl.load(table + slot * ENTRY_WORDS + 1) == k0) | PAIR)
            & ((tl.load(table + slot * ENTRY_WORDS + 2) == k1) | PAIR)
            & ((tl.load(table + slot * ENTRY_WORDS + 3) == s2) | PAIR)
            & (tl.load(table + slot * ENTRY_WORDS + 4) == s3)
            & (tl.load(table + slot * ENTRY_WORDS + 5) == s4)
        )
        probes += 1
    return slot, same, probes


@triton.jit
def _insert_key(table, s0, s1, s2, s3, s4, n, follower, end):
    slot, same, probes = _find_key(table, s0, s1, s2, s3, s4, n)
    offset = table + slot * ENTRY_WORDS
    tl.store(offset, n)
    tl.store(offset + 1, tl.where(n == 5, s0, -1))
    tl.store(offset + 2, tl.where(n >= 4, s1, -1))
    tl.store(offset + 3, s2)
    tl.store(offset + 4, s3)
    tl.store(offset + 5, s4)
    tl.store(offset + 6, follower)
    tl.store(offset + 7, end)
    return probes


@triton.jit
def _prompt_suffix(table, s0, s1, s2, s3, s4, context_len):
    # A missing pair rules out all longer keys. A unique pair
    # determines their followers. Repeated keys still require exact search.
    token = tl.full((), -1, tl.int32)
    matched = tl.full((), 0, tl.int32)
    end = tl.full((), -1, tl.int32)
    total = tl.full((), 0, tl.int32)
    if context_len >= 2:
        slot, hit, used = _find_key(table, s0, s1, s2, s3, s4, 2, True)
        total += used
        if hit:
            row = table + slot * ENTRY_WORDS
            a = tl.load(row + 1)
            b = tl.load(row + 2)
            c = tl.load(row + 3)
            token = tl.load(row + 6)
            end = tl.load(row + 7)
            matched = tl.full((), 2, tl.int32)
            if a == -2:
                for n in tl.static_range(5, 2, -1):
                    if (matched == 2) & (context_len >= n):
                        other, found, probes = _find_key(table, s0, s1, s2, s3, s4, n)
                        total += probes
                        if found:
                            token = tl.load(table + other * ENTRY_WORDS + 6)
                            matched = n
                            end = tl.load(table + other * ENTRY_WORDS + 7)
            else:
                three = (context_len >= 3) & (c >= 0) & (c == s2)
                four = three & (context_len >= 4) & (b >= 0) & (b == s1)
                five = four & (context_len >= 5) & (a >= 0) & (a == s0)
                matched = tl.where(five, 5, tl.where(four, 4, tl.where(three, 3, 2)))
    return token, matched, end, total


@triton.jit
def _lookup_suffix(table, s0, s1, s2, s3, s4, context_len):
    token = tl.full((), -1, tl.int32)
    matched_n = tl.full((), 0, tl.int32)
    end = tl.full((), -1, tl.int32)
    total_probes = tl.full((), 0, tl.int32)
    for n in tl.static_range(5, 2, -1):
        if (token < 0) & (context_len >= n):
            slot, same, probes = _find_key(table, s0, s1, s2, s3, s4, n)
            total_probes += probes
            if same:
                token = tl.load(table + slot * ENTRY_WORDS + 6)
                matched_n = n
                end = tl.load(table + slot * ENTRY_WORDS + 7)
    return token, matched_n, end, total_probes


@triton.jit
def _update_index(table, history, position, root, last_indexed, HISTORY_STRIDE: tl.constexpr):
    probes = tl.full((), 0, tl.int32)
    for end in tl.range(last_indexed + 1, position + 1):
        follower = tl.where(end == position, root, tl.load(history + end * HISTORY_STRIDE))
        s0 = tl.load(history + tl.maximum(end - 5, 0) * HISTORY_STRIDE, end >= 5, other=-1)
        s1 = tl.load(history + tl.maximum(end - 4, 0) * HISTORY_STRIDE, end >= 4, other=-1)
        s2 = tl.load(history + tl.maximum(end - 3, 0) * HISTORY_STRIDE, end >= 3, other=-1)
        s3 = tl.load(history + tl.maximum(end - 2, 0) * HISTORY_STRIDE, end >= 2, other=-1)
        s4 = tl.load(history + tl.maximum(end - 1, 0) * HISTORY_STRIDE, end >= 1, other=-1)
        for n in tl.static_range(3, 6):
            if end >= n:
                probes += _insert_key(table, s0, s1, s2, s3, s4, n, follower, end)
    return probes


@triton.jit
def _update_test_kernel(
    tables, history, positions, last_positions, roots, status, TABLE_STRIDE: tl.constexpr, HISTORY_STRIDE: tl.constexpr
):
    req = tl.program_id(0)
    table = tables + req * TABLE_STRIDE
    row = history + req * HISTORY_STRIDE
    position = tl.load(positions + req)
    last = tl.load(last_positions + req)
    root = tl.load(roots + req)
    valid = (position >= 0) & (position < CONTEXT_LIMIT) & (last <= position)
    count = tl.full((), 0, tl.int32)
    if valid:
        count = _update_index(table, row, position, root, last, 1)
        tl.store(last_positions + req, position)
    tl.store(status + req * 2, ~valid)
    tl.store(status + req * 2 + 1, count)


@triton.jit
def _lookup_test_kernel(tables, contexts, lengths, owners, output, TABLE_STRIDE: tl.constexpr):
    q = tl.program_id(0)
    owner = tl.load(owners + q)
    table = tables + owner * TABLE_STRIDE
    context = contexts + q * 5
    s0, s1, s2 = tl.load(context), tl.load(context + 1), tl.load(context + 2)
    s3, s4 = tl.load(context + 3), tl.load(context + 4)
    token, n, end, probes = _lookup_suffix(table, s0, s1, s2, s3, s4, tl.load(lengths + q))
    tl.store(output + q * 4, token)
    tl.store(output + q * 4 + 1, n)
    tl.store(output + q * 4 + 2, end)
    tl.store(output + q * 4 + 3, probes)


def update_test(tables, history, positions, last_positions, roots):
    status = torch.zeros((tables.shape[0], 2), dtype=torch.int32, device=tables.device)
    _update_test_kernel[(tables.shape[0],)](
        tables,
        history,
        positions,
        last_positions,
        roots,
        status,
        tables.stride(0),
        history.stride(0),
        enable_auto_bind_sub_block=False,
    )
    return status


def lookup_test(tables, contexts, lengths, owners):
    output = torch.empty((contexts.shape[0], 4), dtype=torch.int32, device=tables.device)
    _lookup_test_kernel[(contexts.shape[0],)](
        tables,
        contexts,
        lengths,
        owners,
        output,
        tables.stride(0),
        enable_auto_bind_sub_block=False,
    )
    return output
