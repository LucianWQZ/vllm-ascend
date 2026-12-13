# SPDX-License-Identifier: Apache-2.0
"""UNQUALIFIED bounded cross-request frontend for the unchanged B16/Q1 SDK.

One partial packet and the current dense request K/V are retained. Loading the
next request can transiently overlap the preceding dense source: at most two,
never all resident requests. Every gather/copy/index tensor is paid work.
"""

import torch

from .stable_cross_request_plan import tail_groups


def model_counts(model):
    """Read existing host integers at service boundaries; no tensor reads."""
    result = dict(groups=0, sdk_calls=0, real_rows=0, dense_request_loads=0)
    target = getattr(getattr(model, "language_model", None), "model", None)
    for layer in getattr(target, "layers", ()):
        attention = getattr(getattr(layer, "self_attn", None), "attn", None)
        counts = getattr(getattr(attention, "impl", None), "_amtb_cross_request_counts", {})
        for name in result:
            result[name] += counts.get(name, 0)
    return result


def execute_group(impl, query, output, group, load_dense, canonical_b16_fia):
    """Stage each lane's own ordered KV; dummy lanes are never scattered."""
    bucket = group["bucket"]
    packet = None
    k = v = None
    max_dense_rows = max(r.get("dense_rows_upper_bound", r["kv_length"]) for r in group["requests"])
    stats = dict(
        groups=1,
        dense_request_loads=0,
        sdk_calls=0,
        real_rows=0,
        dummy_rows=0,
        staged_KV_bytes=0,
        index_bytes=0,
        extra_dense_gathers=0,
        structural_max_live_dense_sources=2,
        structural_workspace_bound_bytes=0,
    )

    def new_packet():
        return dict(
            q=query.new_zeros((16, 1, impl.num_heads, impl.head_size)),
            k=query.new_empty((16, bucket, impl.num_kv_heads, impl.head_size)),
            v=query.new_empty((16, bucket, impl.num_kv_heads, impl.head_size)),
            rows=[],
            lengths=[],
        )

    def emit(current, source_k, source_v):
        count = len(current["rows"])
        assert 1 <= count <= 16
        if count < 16:
            current["k"][count:].copy_(
                source_k[0].reshape(1, 1, impl.num_kv_heads, impl.head_size).expand(16 - count, bucket, -1, -1)
            )
            current["v"][count:].copy_(
                source_v[0].reshape(1, 1, impl.num_kv_heads, impl.head_size).expand(16 - count, bucket, -1, -1)
            )
        lengths = current["lengths"] + [1] * (16 - count)
        result = canonical_b16_fia(
            current["q"],
            current["k"],
            current["v"],
            lengths,
            num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads,
            scale=impl.scale,
        )
        destination = torch.tensor(current["rows"], dtype=torch.long, device=query.device)
        output.index_copy_(0, destination, result[:count, 0])
        stats["sdk_calls"] += 1
        stats["real_rows"] += count
        stats["dummy_rows"] += 16 - count
        stats["staged_KV_bytes"] += (current["k"].numel() + current["v"].numel()) * current["k"].element_size()
        stats["index_bytes"] += destination.numel() * destination.element_size()

    for request in group["requests"]:
        # RHS materialization may overlap the previous pair before assignment;
        # it cannot retain a third request. The last pair is explicitly freed.
        k, v = load_dense(request)
        assert k.shape == v.shape and k.ndim == 3 and k.shape[0] == request["kv_length"]
        assert k.dtype == v.dtype == query.dtype == torch.bfloat16
        stats["dense_request_loads"] += 1
        offset = 0
        rows = request["rows"]
        while offset < len(rows):
            if packet is None:
                packet = new_packet()
            first = len(packet["rows"])
            count = min(16 - first, len(rows) - offset)
            current = rows[offset : offset + count]
            indices = []
            for row, visible in current:
                assert ((len(visible) + 127) // 128) * 128 == bucket
                indices.extend(visible + [visible[0]] * (bucket - len(visible)))
            index = torch.tensor(indices, dtype=torch.long, device=query.device)
            # Only one gathered K or V temporary survives each copy statement.
            # This intentionally pays copy staging rather than concatenating
            # whole dense caches or relying on an unqualified out= SDK path.
            packet["k"][first : first + count].copy_(
                k.index_select(0, index).reshape(count, bucket, impl.num_kv_heads, impl.head_size)
            )
            packet["v"][first : first + count].copy_(
                v.index_select(0, index).reshape(count, bucket, impl.num_kv_heads, impl.head_size)
            )
            selected = torch.tensor([row for row, _ in current], dtype=torch.long, device=query.device)
            packet["q"][first : first + count, 0].copy_(query.index_select(0, selected))
            packet["rows"].extend(row for row, _ in current)
            packet["lengths"].extend(len(visible) for _, visible in current)
            stats["index_bytes"] += index.numel() * index.element_size() + selected.numel() * selected.element_size()
            packed = 2 * 16 * bucket * impl.num_kv_heads * impl.head_size * query.element_size()
            dense = 4 * max_dense_rows * impl.num_kv_heads * impl.head_size * k.element_size()
            temporary = count * bucket * impl.num_kv_heads * impl.head_size * query.element_size()
            queries = 3 * 16 * impl.num_heads * impl.head_size * query.element_size()
            stats["structural_workspace_bound_bytes"] = max(
                stats["structural_workspace_bound_bytes"], packed + dense + temporary + queries + stats["index_bytes"]
            )
            offset += count
            if len(packet["rows"]) == 16:
                emit(packet, k, v)
                packet = None
    if packet is not None:
        emit(packet, k, v)
        packet = None
    del k, v
    assert stats["sdk_calls"] == group["new_SDK_calls"] and stats["real_rows"] == group["real_rows"]
    assert stats["dense_request_loads"] == len(group["requests"])
    return stats


def try_short_tree_requests(
    impl,
    query,
    output,
    key,
    value,
    table,
    block_size,
    kv_lengths,
    ends,
    num_tree_requests,
    mask,
    cpu_mask,
    attn_metadata,
    base,
):
    """Pool eligible complete short requests; return handled IDs and counters."""
    if table is None or num_tree_requests < 2:
        return set(), []
    begins = [0] + ends[:-1]
    candidates = []
    for request in range(min(num_tree_requests, len(ends))):
        begin, end = int(begins[request]), int(ends[request])
        width = end - begin
        if not 1 < width < 16:
            continue
        length = int(kv_lengths[request])
        rows = []
        for local in range(width):
            visible = base.metadata_tree_visible_indices(attn_metadata, mask, cpu_mask, request, local, length)
            rows.append((begin + local, visible))
        candidates.append(
            dict(
                request=request,
                begin=begin,
                end=end,
                kv_length=length,
                rows=rows,
                dense_rows_upper_bound=((length + block_size - 1) // block_size) * block_size,
            )
        )
    groups = tail_groups(candidates)
    handled = set()
    stats = []

    def load(request):
        req = request["request"]
        length = request["kv_length"]
        return (
            base.dense_cache(key, table[req], length, block_size, impl.num_kv_heads, impl.head_size),
            base.dense_cache(value, table[req], length, block_size, impl.num_kv_heads, impl.head_size),
        )

    for group in groups:
        stats.append(execute_group(impl, query, output, group, load, base.canonical_b16_fia))
        handled.update(request["request"] for request in group["requests"])
    return handled, stats
