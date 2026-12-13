# SPDX-License-Identifier: Apache-2.0
"""UNQUALIFIED isolated v6 B16/Q1 own-KV128 candidate; all calls/copies are paid.

This numerical version is independent of the AMTB switch. Native is
the default. Outer cache writes and transfer fences stay in the caller.
"""

import torch
import torch_npu

NUMERICAL_VERSION = "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6"
# Current context2048 plus at most48 non-root trial nodes and one root row.
# This is a bounded temporary-tree domain, not support for a larger context.
MAX_VALID_KV = 2097
MAX_KV_BUCKET = 2176


def causal_indices(kv_length, query_count, local_query):
    length = kv_length - query_count + local_query + 1
    assert 1 <= length <= kv_length
    return list(range(length))


def mask_indices(mask, kv_length):
    assert len(mask) >= kv_length
    indices = [i for i, value in enumerate(mask[:kv_length]) if not value]
    assert indices
    return indices


def dense_cache(cache, table, kv_length, block_size, heads, dim):
    ids = table[: (kv_length + block_size - 1) // block_size].to(dtype=torch.long)
    # Paged ND caches can have a padded physical page stride. index_select
    # materializes that entire strided pool on NPU before selecting a few pages.
    # The existing tree transport copies the same valid ordered page payloads
    # directly; the metadata contract already guarantees valid prefix page IDs.
    if (
        cache.device.type == "npu"
        and cache.dtype == torch.bfloat16
        and cache.ndim == 3
        and cache.shape[1:] == (block_size, heads * dim)
        and cache.stride(2) == 1
        and cache.stride(1) == heads * dim
        and cache.stride(0) > block_size * heads * dim
    ):
        from vllm_ascend.ops.triton.spec_decode.tree.kv_transport import (
            gather_tree_cache_rows,
        )

        pages = cache.new_empty((ids.numel(), *cache.shape[1:]))
        gather_tree_cache_rows(cache, ids.reshape(-1, 1), pages)
    else:
        pages = cache.index_select(0, ids)
    if pages.ndim == 4 and pages.shape[1] == heads and (pages.shape[2] == block_size):
        pages = pages.transpose(1, 2)
    assert pages.shape[1] == block_size
    return pages.reshape(-1, heads, dim)[:kv_length]


def metadata_tree_mask_cpu(attn_metadata, mask):
    # This eager metadata is newly constructed for the current forward. Its
    # immutable mask view is shared by attention layers, never across steps.
    saved = getattr(attn_metadata, "_amtb_v4_tree_mask_cpu_snapshot", None)
    if saved is None:
        snapshot = mask.detach().cpu()
        attn_metadata._amtb_v4_tree_mask_cpu_snapshot = (mask, snapshot)
    else:
        source, snapshot = saved
        assert source is mask and snapshot.shape == mask.shape
    return snapshot


def metadata_tree_visible_indices(attn_metadata, mask, cpu_mask, request, local, kv_length):
    saved = getattr(attn_metadata, "_amtb_v4_tree_visible_indices", None)
    if saved is None:
        saved = (mask, {})
        attn_metadata._amtb_v4_tree_visible_indices = saved
    source, cache = saved
    assert source is mask
    # The effective key includes mask identity, request, local row and KV length.
    # Replace an entry when length changes, bounding storage to one list per row.
    key = (request, local)
    entry = cache.get(key)
    if entry is None or entry[0] != kv_length:
        entry = (
            kv_length,
            mask_indices(cpu_mask[request, 0, local].tolist(), kv_length),
        )
        cache[key] = entry
    return entry[1]


def b16_visible_batches(rows):
    """Use each row's own valid-KV bucket, independent of other requests/rows."""
    groups, seen = {}, set()
    for row, visible in rows:
        assert type(row) is int and row >= 0 and row not in seen
        assert visible and 1 <= len(visible) <= MAX_VALID_KV
        assert all(type(index) is int and index >= 0 for index in visible)
        seen.add(row)
        bucket = ((len(visible) + 127) // 128) * 128
        groups.setdefault(bucket, []).append((row, visible))
    for bucket, group in groups.items():
        for offset in range(0, len(group), 16):
            yield bucket, group[offset : offset + 16]


def b16_causal_batches(begin, width, kv_length):
    """Stream monotone causal buckets without keeping quadratic host lists."""
    assert 0 <= begin and 1 <= width <= kv_length <= MAX_VALID_KV  # noqa: SIM300 - retain qualified expression
    current_bucket, rows = None, []
    for local in range(width):
        length = kv_length - width + local + 1
        bucket = ((length + 127) // 128) * 128
        if rows and (bucket != current_bucket or len(rows) == 16):
            yield current_bucket, rows
            rows = []
        current_bucket = bucket
        rows.append((begin + local, list(range(length))))
    if rows:
        yield current_bucket, rows


def canonical_b16_fia(query, key, value, kv_lengths, *, num_heads, num_kv_heads, scale):
    """Exact standalone v6 SDK call shared unchanged by probe and integration."""
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    assert query.device == key.device == value.device
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    assert query.ndim == key.ndim == value.ndim == 4
    assert query.shape[:2] == (16, 1) and key.shape == value.shape and key.shape[0] == 16
    assert 128 <= key.shape[1] <= MAX_KV_BUCKET and key.shape[1] % 128 == 0
    assert query.shape[2] == num_heads and key.shape[2] == num_kv_heads
    assert query.shape[3] == key.shape[3] and num_heads % num_kv_heads == 0
    assert len(kv_lengths) == 16 and all(type(length) is int and 1 <= length <= key.shape[1] for length in kv_lengths)
    result = torch_npu.npu_fused_infer_attention_score(
        query=query,
        key=key,
        value=value,
        input_layout="BSND",
        actual_seq_lengths=[1] * 16,
        actual_seq_lengths_kv=kv_lengths,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        scale=scale,
        sparse_mode=0,
    )[0]
    assert result.shape == query.shape
    return result


def execute_b16_qs1(impl, query, output, key, value, semantic, bucket, *, padding_value=None):
    """Pay batched index gathers, fixed B16/Q1 FIA, and one real-row scatter.

    Physical tail query lanes are zero queries with legal KV length one. No
    dummy lane is scattered to a verifier row. Padding repeats a valid source
    row; actual_seq_lengths_kv excludes it. Diagnostic poison is never the hot
    implementation. K/V staging is released before the next bounded chunk.
    """
    count = len(semantic)
    assert 1 <= count <= 16 and 128 <= bucket <= MAX_KV_BUCKET and bucket % 128 == 0
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    assert query.ndim == key.ndim == value.ndim == 3
    assert query.device == output.device == key.device == value.device
    assert key.shape == value.shape and tuple(key.shape[1:]) == (
        impl.num_kv_heads,
        impl.head_size,
    )
    assert query.shape == output.shape and tuple(query.shape[1:]) == (
        impl.num_heads,
        impl.head_size,
    )
    rows, lengths, indices = [], [], []
    for row, visible in semantic:
        assert row < query.shape[0] and visible
        assert ((len(visible) + 127) // 128) * 128 == bucket
        assert all(0 <= index < key.shape[0] for index in visible)
        rows.append(row)
        lengths.append(len(visible))
        indices.extend(visible + [visible[0]] * (bucket - len(visible)))
    assert len(set(rows)) == count
    indices.extend([0] * ((16 - count) * bucket))
    lengths.extend([1] * (16 - count))
    index_tensor = torch.tensor(indices, dtype=torch.long, device=query.device)
    row_tensor = torch.tensor(rows, dtype=torch.long, device=query.device)
    packed_k = key.index_select(0, index_tensor).reshape(16, bucket, impl.num_kv_heads, impl.head_size)
    packed_v = value.index_select(0, index_tensor).reshape(16, bucket, impl.num_kv_heads, impl.head_size)
    packed_q = query.new_zeros((16, 1, impl.num_heads, impl.head_size))
    packed_q[:count, 0].copy_(query.index_select(0, row_tensor))
    if padding_value is not None:
        for lane, length in enumerate(lengths):
            packed_k[lane, length:].fill_(padding_value)
            packed_v[lane, length:].fill_(padding_value)
    result = canonical_b16_fia(
        packed_q,
        packed_k,
        packed_v,
        lengths,
        num_heads=impl.num_heads,
        num_kv_heads=impl.num_kv_heads,
        scale=impl.scale,
    )
    assert tuple(result.shape) == (16, 1, impl.num_heads, impl.head_size)
    output.index_copy_(0, row_tensor, result[:count, 0])
    return dict(
        physical_B=16,
        physical_Q=1,
        physical_K=bucket,
        real_semantic_queries=count,
        dummy_queries=16 - count,
        actual_KV_lengths=lengths,
        sdk_calls=1,
        packed_KV_bytes=(packed_k.numel() + packed_v.numel()) * packed_k.element_size(),
        index_bytes=index_tensor.numel() * index_tensor.element_size(),
        diagnostic_padding_poison=padding_value,
    )


def canonical_valid_prefix_attention(self, query, key, value, kv_cache, attn_metadata, output):
    assert query.dtype == torch.bfloat16 and query.ndim == 3
    assert not bool(getattr(self.vllm_config.compilation_config, "use_cudagraph", False))
    key, value, block_size, table, kv_lengths = self._get_fia_params(key, value, attn_metadata, kv_cache)
    if isinstance(kv_lengths, torch.Tensor):
        kv_lengths = kv_lengths.cpu().reshape(-1).tolist()
    ends = list(attn_metadata.actual_seq_lengths_q)
    assert len(ends) == len(kv_lengths)
    if table is None:
        # _get_fia_params uses cumulative TND KV endpoints for PrefillNoCache.
        # Target self-attention has identical query/KV boundaries.
        assert list(kv_lengths) == ends
        kv_lengths = [int(end) - int(begin) for begin, end in zip([0] + ends[:-1], ends)]
    mask = attn_metadata.attn_mask
    tree = mask is not None and mask.ndim == 4
    cpu_mask = None
    num_tree_requests = int(attn_metadata.num_decodes) if tree else 0
    if tree:
        assert 0 <= num_tree_requests <= mask.shape[0]
        cpu_mask = metadata_tree_mask_cpu(attn_metadata, mask)
    handled_requests = set()
    # Only complete short requests whose own KV rows occupy one bucket pool.
    # Wide/bucket-crossing requests retain the original implementation.
    if tree and table is not None and num_tree_requests >= 2:
        starts = [0] + ends[:-1]
        if sum(1 < int(ends[r]) - int(starts[r]) < 16 for r in range(min(num_tree_requests, len(ends)))) >= 2:
            import sys

            from vllm_ascend.ops.stable_attention_cross_request import try_short_tree_requests

            handled_requests, cross_stats = try_short_tree_requests(
                self,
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
                sys.modules[__name__],
            )
            if cross_stats:
                counts = getattr(self, "_amtb_cross_request_counts", None)
                if counts is None:
                    counts = {"groups": 0, "sdk_calls": 0, "real_rows": 0, "dense_request_loads": 0}
                    self._amtb_cross_request_counts = counts
                for stats in cross_stats:
                    for name in counts:
                        counts[name] += stats[name]
    begin = 0
    for request, (end, kv_length) in enumerate(zip(ends, kv_lengths)):
        end, kv_length = (int(end), int(kv_length))
        width = end - begin
        if request in handled_requests:
            begin = end
            continue
        if not width:
            continue
        if table is None:
            assert kv_length == width
            k = key[begin:end].reshape(width, self.num_kv_heads, self.head_size)
            v = value[begin:end].reshape(width, self.num_kv_heads, self.head_size)
        else:
            k = dense_cache(
                key,
                table[request],
                kv_length,
                block_size,
                self.num_kv_heads,
                self.head_size,
            )
            v = dense_cache(
                value,
                table[request],
                kv_length,
                block_size,
                self.num_kv_heads,
                self.head_size,
            )
        if request < num_tree_requests:
            rows = []
            for local in range(width):
                assert width <= cpu_mask.shape[2]
                visible = metadata_tree_visible_indices(attn_metadata, mask, cpu_mask, request, local, kv_length)
                rows.append((begin + local, visible))
            batches = b16_visible_batches(rows)
        else:
            batches = b16_causal_batches(begin, width, kv_length)
        for bucket, semantic in batches:
            execute_b16_qs1(self, query, output, k, v, semantic, bucket)
        begin = end
    assert begin == query.shape[0]
    return output
