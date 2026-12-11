# SPDX-License-Identifier: Apache-2.0
"""Bounded common QS1 attention reference; all calls/copies are paid.

This numerical version is independent of the AMTB switch. Native is
the default. Outer cache writes and transfer fences stay in the caller.
"""

import torch
import torch_npu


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
        from vllm_ascend.ops.triton.spec_decode.tree.kv_transport import gather_tree_cache_rows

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
        entry = (kv_length, mask_indices(cpu_mask[request, 0, local].tolist(), kv_length))
        cache[key] = entry
    return entry[1]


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
    begin = 0
    for request, (end, kv_length) in enumerate(zip(ends, kv_lengths)):
        end, kv_length = (int(end), int(kv_length))
        width = end - begin
        if not width:
            continue
        if table is None:
            assert kv_length == width
            k = key[begin:end].reshape(width, self.num_kv_heads, self.head_size)
            v = value[begin:end].reshape(width, self.num_kv_heads, self.head_size)
        else:
            k = dense_cache(key, table[request], kv_length, block_size, self.num_kv_heads, self.head_size)
            v = dense_cache(value, table[request], kv_length, block_size, self.num_kv_heads, self.head_size)
        for local in range(width):
            if request < num_tree_requests:
                assert width <= cpu_mask.shape[2]
                visible = metadata_tree_visible_indices(attn_metadata, mask, cpu_mask, request, local, kv_length)
                indices = torch.tensor(visible, dtype=torch.long, device=query.device)
                current_k = k.index_select(0, indices)
                current_v = v.index_select(0, indices)
            else:
                visible = causal_indices(kv_length, width, local)
                current_k = k[: len(visible)].contiguous()
                current_v = v[: len(visible)].contiguous()
            q = query[begin + local : begin + local + 1].unsqueeze(0).contiguous()
            result = torch_npu.npu_fused_infer_attention_score(
                query=q,
                key=current_k.unsqueeze(0).contiguous(),
                value=current_v.unsqueeze(0).contiguous(),
                input_layout="BSND",
                actual_seq_lengths=[1],
                actual_seq_lengths_kv=[len(visible)],
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                scale=self.scale,
                sparse_mode=0,
            )[0]
            output[begin + local].copy_(result.reshape(1, self.num_heads, self.head_size)[0])
        begin = end
    assert begin == query.shape[0]
    return output
