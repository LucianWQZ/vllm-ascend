# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded evidence of the committed state actually read by one tree Target.

Explicit diagnostic only. This inventories the current BS1 GDN/tree path, not
all mutable engine state, and does not qualify a full-engine counterfactual.
"""

from __future__ import annotations


class BoundedCopies:
    def __init__(self, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("A positive diagnostic payload limit is required")
        self.limit = limit
        self.bytes = 0
        self.memo = {}

    def copy(self, tensor):
        key = id(tensor)
        previous = self.memo.get(key)
        if previous is not None and previous[0] is tensor:
            return previous[1]
        size = tensor.numel() * tensor.element_size()
        if self.bytes + size > self.limit:
            raise ValueError("Committed-state diagnostic would exceed its byte limit")
        self.bytes += size
        result = tensor.detach().cpu().clone()
        self.memo[key] = (tensor, result)
        return result


def gdn_committed_reads(conv, ssm, metadata, parents, copies, *, conv_dim_first):
    """Capture root SSM and the exact anchored conv columns, not unused pages."""
    import torch

    spec = metadata.spec_decode_metadata
    tokens = int(metadata.num_actual_tokens)
    if metadata.num_prefills or metadata.num_decodes or tokens < 2:
        raise ValueError("Committed-state evidence requires a pure tree decode")
    if spec.init_state_indices is None or spec.conv_prefix_src is None or spec.conv_window_rows is None:
        raise ValueError("This GDN path has no explicit tree read indices")
    init = copies.copy(spec.init_state_indices).reshape(-1)[:tokens]
    states = copies.copy(metadata.spec_state_indices_tensor).reshape(-1)[:tokens]
    parents = parents.reshape(-1)[: tokens - 1]
    if len(init) != tokens or len(states) != tokens or len(parents) != tokens - 1:
        raise ValueError("GDN read tables do not span actual Target tokens")
    for node in range(1, tokens):
        parent = int(parents[node - 1])
        if not 0 <= parent < node or int(init[node]) != int(states[parent]):
            raise ValueError("A non-root GDN node reads a state not produced by its earlier parent")
    route = "direct"
    if spec.verify_plan is not None:
        plan = spec.verify_plan
        actual = copies.copy(plan.actual_seq_lengths).tolist()
        if plan.rows != 1 or actual != [0, tokens]:
            raise ValueError("The indexed plan is not the actual BS1 token row")
        token_indices = copies.copy(plan.token_indices).reshape(-1)[:tokens]
        out_indices = copies.copy(plan.out_indices).reshape(-1)[:tokens]
        if not torch.equal(token_indices, torch.arange(tokens)) or not torch.equal(out_indices, token_indices):
            raise ValueError("The indexed plan reorders this diagnostic's Target tokens")
        if not torch.equal(copies.copy(plan.init_state_indices).reshape(-1)[:tokens], init):
            raise ValueError("The actual indexed consumer reads a different init-state table")
        if not torch.equal(copies.copy(plan.state_indices).reshape(-1)[:tokens], states):
            raise ValueError("The actual indexed consumer writes a different state table")
        route = "indexed"
    root = int(init[0])
    conv_page = int(copies.copy(spec.spec_causal_conv1d.cache_indices).reshape(-1)[0])
    if not 0 <= root < ssm.shape[0] or not 0 <= conv_page < conv.shape[0]:
        raise ValueError("GDN root read references an invalid physical page")
    columns = copies.copy(spec.conv_prefix_src).reshape(-1).tolist()
    axis = 2 if conv_dim_first else 1
    if not columns or any(not 0 <= column < conv.shape[axis] for column in columns):
        raise ValueError("The committed conv history has invalid source columns")
    # Copy each selected column before stacking. Indexing the complete padded
    # cache can otherwise materialize every allocated speculative state page.
    history = torch.stack(
        [
            copies.copy(conv[conv_page, :, column] if conv_dim_first else conv[conv_page, column, :])
            for column in columns
        ]
    )
    return {
        "consumer_route": route,
        "root_ssm_page": root,
        "ssm_cache_shape": tuple(ssm.shape),
        "ssm_cache_stride": tuple(ssm.stride()),
        "root_ssm": copies.copy(ssm[root]),
        "conv_page": conv_page,
        "conv_source_columns": columns,
        "conv_dim_first": conv_dim_first,
        "conv_cache_shape": tuple(conv.shape),
        "conv_cache_stride": tuple(conv.stride()),
        "committed_conv_history_oldest_first": history,
        "all_nonroot_initial_reads_produced_within_this_target": True,
    }


def linear_prefix_read(cache, table, prefix, block_size, copies):
    """Normalize only computed linear KV tokens into semantic position order."""
    import torch

    if prefix < 1 or cache.ndim < 3 or cache.shape[1] != block_size:
        raise ValueError("The actual linear KV cache does not have the declared token-page layout")
    count = (prefix + block_size - 1) // block_size
    if table.numel() < count:
        raise ValueError("The actual block table cannot span the computed prefix")
    pages = copies.copy(table[:count]).tolist()
    if any(not 0 <= page < cache.shape[0] for page in pages):
        raise ValueError("The computed KV prefix references an invalid physical page")
    parts = [
        copies.copy(cache[page, : min(block_size, prefix - index * block_size)]) for index, page in enumerate(pages)
    ]
    return {
        "computed_prefix_length": prefix,
        "kernel_block_size": block_size,
        "physical_pages": pages,
        "cache_shape": tuple(cache.shape),
        "cache_stride": tuple(cache.stride()),
        "computed_prefix_values": torch.cat(parts, dim=0),
    }


def snapshot_committed_target_reads(runner, batch, metadata, *, byte_limit):
    """Capture one BS1 decode's existing read-state after a diagnostic drain."""
    import torch
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from vllm_ascend.worker.v2.spec_decode.tree.diagnostic_trace import _host, snapshot_metadata
    from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import iter_unique_kv_cache_tensors

    if batch.num_reqs != 1 or bool(batch.is_prefilling_np[0]) or int(batch.query_start_loc_np[0]) != 0:
        raise ValueError("Committed-read snapshots currently support only one real tree-decode request")
    if batch.num_tokens != batch.num_tokens_after_padding:
        raise ValueError("This committed-read diagnostic does not qualify padded Target rows")
    device = batch.input_ids.device.type
    if device != "npu":
        raise ValueError("The live state snapshot is qualified only for the actual NPU runtime")
    # All device/aux streams must finish writes from the previous Target and
    # metadata preparation. This is deliberately outside performance timing.
    torch.npu.synchronize()
    copies = BoundedCopies(byte_limit)
    prefix = int(batch.num_computed_tokens_np[0])
    if int(copies.copy(batch.positions[:1])[0]) != prefix:
        raise ValueError("The Target root position is not the actual computed-prefix boundary")
    context = runner.compilation_config.static_forward_context
    draft_names = set(runner.speculator.draft_attn_layer_names)
    states, per_layer, opaque = runner.req_states, {}, []
    for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        target_names = [name for name in group.layer_names if name not in draft_names]
        if not target_names:
            continue
        slot = int(batch.idx_mapping_np[0])
        count = int(runner.block_tables.num_blocks.np[group_id, slot])
        table = runner.block_tables.block_tables[group_id].gpu
        if not 0 < count <= table.shape[1]:
            raise ValueError("The native active allocation has no bounded block-table ownership")
        owned_pages = copies.copy(table[slot, :count])
        for name in target_names:
            layer = context.get(name)
            actual_metadata = metadata.get(name)
            if layer is None or actual_metadata is None:
                raise ValueError(f"Missing actual Target layer/state metadata binding: {name}")
            caches = iter_unique_kv_cache_tensors(layer.kv_cache)
            if getattr(actual_metadata, "spec_decode_metadata", None) is not None:
                if len(caches) != 2:
                    raise ValueError("The actual GDN binding is not its conv/SSM pair")
                read = gdn_committed_reads(
                    caches[0],
                    caches[1],
                    actual_metadata,
                    copies.copy(batch.tree_parents),
                    copies,
                    conv_dim_first=is_conv_state_dim_first(),
                )
                if not {read["root_ssm_page"], read["conv_page"]} <= set(owned_pages.tolist()):
                    raise ValueError("The GDN consumer references another allocation's committed state")
                kind = "gdn_committed_reads"
            else:
                if len(caches) != 2 or actual_metadata.block_tables is None:
                    raise ValueError("The actual attention binding is not its linear K/V pair")
                block_size = runner.block_tables.kernel_block_sizes[group_id]
                table = actual_metadata.block_tables[0]
                needed = (prefix + block_size - 1) // block_size
                if needed > count or not torch.equal(copies.copy(table[:needed]), owned_pages[:needed]):
                    raise ValueError("The attention consumer's computed-prefix table differs from native ownership")
                read = {
                    "key": linear_prefix_read(caches[0], table, prefix, block_size, copies),
                    "value": linear_prefix_read(caches[1], table, prefix, block_size, copies),
                }
                kind = "linear_computed_prefix"
            per_layer[name] = {
                "kind": kind,
                "group_id": group_id,
                "read_state": read,
                "actual_metadata": snapshot_metadata(actual_metadata, opaque, path=name, copier=copies.copy),
            }
    if not per_layer:
        raise ValueError("No actual Target state bindings were captured")
    request_state = {
        "num_computed_tokens": copies.copy(states.num_computed_tokens.gpu[batch.idx_mapping]),
        "total_len": copies.copy(states.total_len.gpu[batch.idx_mapping]),
        "last_sampled_tokens": copies.copy(states.last_sampled_tokens[batch.idx_mapping]),
        "previous_path": copies.copy(runner.model_state._tree_prev_path[batch.idx_mapping]),
        "previous_num_sampled": copies.copy(runner.model_state._tree_prev_num_sampled[batch.idx_mapping]),
        "accepted_state_cursor": copies.copy(runner.model_state.num_accepted_tokens_gpu[batch.idx_mapping]),
    }
    torch.npu.synchronize()
    return {
        "scope": "pre-Target committed KV prefix, root GDN SSM and anchored conv history; not full-engine replay",
        "request_ids": list(batch.req_ids[:1]),
        "slot_indices": _host(batch.idx_mapping),
        "computed_prefix": prefix,
        "actual_target_tokens": batch.num_tokens,
        "input_ids": copies.copy(batch.input_ids),
        "positions": copies.copy(batch.positions),
        "kv_cache_positions": copies.copy(batch.kv_cache_positions),
        "request_state": request_state,
        "layers": per_layer,
        "opaque_metadata": opaque,
        "diagnostic_device_drain_before_and_after": True,
        "copied_tensor_payload_bytes": copies.bytes,
        "tensor_payload_byte_limit": byte_limit,
        "physical_state_replay_qualified": False,
        "missing_for_full_replay": [
            "operator workspaces and mutable module/runtime buffers",
            "independent restore and same-shape replay proof",
        ],
    }
