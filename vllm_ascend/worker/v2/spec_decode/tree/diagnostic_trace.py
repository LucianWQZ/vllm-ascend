# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicitly installed, slow Target-to-commit diagnostics.

This module is never imported by the serving path. It performs synchronous
copies and is unsuitable for performance measurement. A request-local accepted
count is deliberately not used to guess a Target invocation or output offset.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from enum import Enum
from pathlib import Path
from types import MethodType

TREE_FIELDS = ("tokens", "depths", "parents", "num_nodes", "visibility", "first_child", "next_sibling")


def target_token_links(row, sampled, accepted_path, argmax_ids, logits_indices):
    """Join verifier outputs to their actual logits and Target query rows.

    ``accepted_path`` contains non-root node IDs. Output j is predicted by
    root for j=0 and by the previously accepted node otherwise. This also
    handles the bonus token after a fully accepted maximum-depth path.
    """
    count = len(sampled)
    if count == 0:
        return []
    nodes = [0, *accepted_path[: count - 1]] if row["tree_verification"] else [0]
    if len(nodes) != count or any(type(node) is not int or node < 0 for node in nodes):
        raise ValueError("Sampled count does not match a complete accepted path")
    links = []
    for local_output, (token, node) in enumerate(zip(sampled, nodes)):
        logit_row = row["logit_start"] + node
        if not row["logit_start"] <= logit_row < row["logit_end"]:
            raise ValueError("Accepted node exceeds actual request logit rows")
        if argmax_ids[logit_row] != token:
            raise ValueError("Verifier output differs from the actual Target argmax")
        target_row = logits_indices[logit_row]
        if not row["query_start"] <= target_row < row["query_end"]:
            raise ValueError("Logits index belongs to another request's Target rows")
        links.append(
            {
                "output_offset": row["output_offset_before"] + local_output,
                "token_id": token,
                "source_node_id": node if row["tree_verification"] else None,
                "target_query_row": target_row,
                "target_logit_row": logit_row,
            }
        )
    return links


def find_committed_token(events, request_id, offset):
    """Require an ordered sample -> successful native commit connection."""
    matches = []
    samples = {}
    for event in events:
        if event["event"] == "sample":
            samples[event["target_id"]] = event
        if event["event"] != "commit":
            continue
        sample = samples.get(event["target_id"])
        if sample is None:
            raise ValueError("Commit has no earlier Target/sample record")
        if event["sample_event_seq"] != sample["event_seq"]:
            raise ValueError("Commit refers to a different sample generation")
        for row in sample["rows"]:
            if row["request_id"] == request_id:
                for token in row["token_links"]:
                    if token["output_offset"] == offset:
                        matches.append({"sample": sample, "commit": event, "row": row, "token": token})
    if len(matches) != 1:
        raise ValueError(f"Expected one committed producer for token {offset}; found {len(matches)}")
    return matches[0]


def target_semantic_path(target_inputs, row, token):
    """Read one predictor's ancestry from actual packed Target inputs.

    Parent/depth/mask arrays contain non-root nodes. Root is query offset zero.
    These are semantic operands, not evidence of equal physical prefix state.
    """
    start, end = row["query_start"], row["query_end"]
    source = token["source_node_id"]
    if source is None:
        nodes = [token["target_query_row"] - start]
    else:
        index = row["row_in_batch"]
        parents = target_inputs["tree"]["parents"][index]
        if token["target_query_row"] != start + source:
            raise ValueError("The actual Target row does not have its recorded tree-node offset")
        nodes, cursor = [], source
        while cursor:
            if type(cursor) is not int or not 0 < cursor < end - start:
                raise ValueError("The source ancestry exceeds its actual Target row")
            nodes.append(cursor)
            parent = parents[cursor - 1]
            if type(parent) is not int or not 0 <= parent < cursor:
                raise ValueError("The source ancestry is cyclic or has a later parent")
            cursor = parent
        nodes = [0, *reversed(nodes)]
        if source:
            visibility = target_inputs["tree"]["visibility"][index][source - 1]
            visible = [node + 1 for node, allowed in enumerate(visibility) if allowed]
            if visible != nodes[1:]:
                raise ValueError("The actual visibility mask does not equal the source ancestry")
        depths = target_inputs["tree"]["depths"][index]
        if any(depths[node - 1] != depth for depth, node in enumerate(nodes) if node):
            raise ValueError("The actual source depths do not match its ancestry")
    path = []
    for node in nodes:
        query = start + node
        if not start <= query < end:
            raise ValueError("A source input belongs to another request")
        path.append(
            {
                "node_id": node if source is not None else None,
                "target_query_row": query,
                "token_id": target_inputs["input_ids"][query],
                "position": target_inputs["positions"][query],
                "kv_cache_position": target_inputs["kv_cache_positions"][query],
            }
        )
    return path


def _host(value):
    """Small tensors are copied only in this explicitly slow diagnostic."""
    if value is None or type(value) in (str, int, float, bool):
        return value
    if dataclasses.is_dataclass(value):
        return {field.name: _host(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): _host(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_host(item) for item in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported diagnostic value: {type(value).__name__}")


class TargetCommitTrace:
    """One trace per TP worker; never used to claim uninstrumented TPS."""

    def __init__(
        self,
        runner,
        path,
        *,
        max_output_offset=96,
        snapshot_target_ids=(),
        snapshot_byte_limit=256 << 20,
        layer0_target2=False,
        layer0_byte_limit=16 << 20,
        projection_operands=False,
    ):
        self.runner = runner
        self.path = Path(path)
        self.max_output_offset = max_output_offset
        self.snapshot_target_ids = frozenset(snapshot_target_ids)
        self.snapshot_byte_limit = snapshot_byte_limit
        self.layer0_target2 = layer0_target2
        self.layer0_byte_limit = layer0_byte_limit
        self.projection_operands = projection_operands
        self.layer0_observation = None
        self.target_id = 0
        self.event_seq = 0
        self.proposal_id = 0
        self.current = None
        self.sample_event_seq = None
        self.in_sample = False
        self.logits = None
        self.publications = {}
        self.slot_generations = {}
        self.originals = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x", encoding="utf8", buffering=1)

    def emit(self, event, **payload):
        self.event_seq += 1
        record = {"event": event, "event_seq": self.event_seq, **payload}
        self.stream.write(json.dumps(record, sort_keys=True) + "\n")
        return self.event_seq

    def patch(self, owner, name, callback):
        original = getattr(owner, name)
        self.originals.append((owner, name, original))

        def wrapped(_owner, *args, **kwargs):
            return callback(original, *args, **kwargs)

        setattr(owner, name, MethodType(wrapped, owner))

    def install(self):
        runner = self.runner
        original_sources = {
            "runner": runner.sample.__func__.__code__.co_filename,
            "proposer": runner.speculator.propose.__func__.__code__.co_filename,
            "builder": runner.speculator.tree_builder.build.__func__.__code__.co_filename,
            "commit": runner.postprocess_sampled.__func__.__code__.co_filename,
        }
        # The published finite8 profile also fixes this common candidate stream.
        # The native BS1 diagnostic does not claim that business/lifecycle
        # profile. Set only the explicit common builder contract, in every arm.
        original_common_top64 = runner.speculator.tree_builder.common_top64
        runner.speculator.tree_builder.common_top64 = True
        self.patch(runner.req_states, "add_request", self.add_request)
        self.patch(runner, "_remove_request", self.remove_request)
        self.patch(runner, "prepare_inputs", self.prepare_inputs)
        self.patch(runner.model_state, "prepare_attn", self.prepare_model_attn)
        self.patch(runner, "sample", self.sample)
        self.patch(runner.model, "compute_logits", self.compute_logits)
        self.patch(runner, "postprocess_sampled", self.commit)
        self.patch(runner.speculator, "propose", self.propose)
        self.patch(runner.draft_tokens_handler, "set_draft_tokens", self.publish)
        if self.layer0_target2:
            from vllm_ascend.worker.v2.spec_decode.tree.diagnostic_layer0 import Layer0Observation

            self.layer0_observation = Layer0Observation(
                self, byte_limit=self.layer0_byte_limit, projection_operands=self.projection_operands
            )
            self.layer0_observation.install()
        self.emit(
            "installed",
            scope="synchronous eager tree diagnostic; not a performance run",
            source_file=__file__,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            max_output_offset=self.max_output_offset,
            snapshot_target_ids=sorted(self.snapshot_target_ids),
            layer0_target2=self.layer0_target2,
            original_sources=original_sources,
            original_common_top64=original_common_top64,
            actual_builder_common_top64=runner.speculator.tree_builder.common_top64,
            native_profile=None
            if runner.speculator.tree_config.amtb_profile is None
            else runner.speculator.tree_config.amtb_profile,
            physical_state_replay_qualified=False,
        )

    def add_request(self, original, req_id, *args, **kwargs):
        result = original(req_id, *args, **kwargs)
        slot = self.runner.req_states.req_id_to_index[req_id]
        generation = self.slot_generations.get(slot, 0) + 1
        self.slot_generations[slot] = generation
        self.publications.pop(req_id, None)
        self.emit("request_add", request_id=req_id, slot=slot, slot_generation=generation)
        return result

    def remove_request(self, original, req_id):
        slot = self.runner.req_states.req_id_to_index.get(req_id)
        result = original(req_id)
        self.emit("request_remove", request_id=req_id, previous_slot=slot, removed=result)
        self.publications.pop(req_id, None)
        return result

    def prepare_inputs(self, original, *args, **kwargs):
        batch = original(*args, **kwargs)
        self.target_id += 1
        states = self.runner.req_states
        total = _host(states.total_len.gpu[batch.idx_mapping])
        prompt = _host(states.prompt_len.np[batch.idx_mapping_np])
        qsl, cu = _host(batch.query_start_loc_np), _host(batch.cu_num_logits_np)
        rows = []
        for index, req_id in enumerate(batch.req_ids[: batch.num_reqs]):
            slot = int(batch.idx_mapping_np[index])
            published = self.publications.get(req_id)
            drafts = 0 if batch.num_draft_tokens_per_req is None else int(batch.num_draft_tokens_per_req[index])
            row = {
                "request_id": req_id,
                "slot": slot,
                "slot_generation": self.slot_generations.get(slot),
                "row_in_batch": index,
                "output_offset_before": total[index] - prompt[index],
                "computed_prefix_before": int(batch.num_computed_tokens_np[index]),
                "query_start": qsl[index],
                "query_end": qsl[index + 1],
                "logit_start": cu[index],
                "logit_end": cu[index + 1],
                "scheduled_nonroot_nodes": drafts,
                "tree_verification": not bool(batch.is_prefilling_np[index]) and drafts > 0,
                "publication": published,
            }
            if published is not None and published["slot_generation"] != row["slot_generation"]:
                raise RuntimeError("A Target row consumed another slot generation's publication")
            rows.append(row)
        self.current = {"target_id": self.target_id, "rows": rows, "num_tokens": batch.num_tokens}
        self.current["record"] = any(row["output_offset_before"] <= self.max_output_offset for row in rows)
        if self.current["record"]:
            self.emit(
                "target_inputs",
                target_id=self.target_id,
                rows=rows,
                num_tokens=batch.num_tokens,
                num_tokens_after_padding=batch.num_tokens_after_padding,
                input_ids=_host(batch.input_ids),
                positions=_host(batch.positions),
                kv_cache_positions=_host(batch.kv_cache_positions),
                logits_indices=_host(batch.logits_indices),
                tree={name: _host(getattr(batch, "tree_" + name)) for name in TREE_FIELDS},
            )
        return batch

    def prepare_model_attn(self, original, batch, *args, **kwargs):
        metadata = original(batch, *args, **kwargs)
        if self.current is not None and self.target_id in self.snapshot_target_ids:
            # Snapshot is intentionally after native preprocess_state and metadata
            # creation, before the Target forward. Only existing state actually
            # read by this BS1 tree is saved, with its real consumer indices.
            from vllm_ascend.worker.v2.spec_decode.tree.diagnostic_state import snapshot_committed_target_reads

            snapshot = snapshot_committed_target_reads(
                self.runner, batch, metadata, byte_limit=self.snapshot_byte_limit
            )
            snapshot["target_id"] = self.target_id
            snapshot["target_rows"] = _host(self.current["rows"])
            filename = self.path.with_name(f"{self.path.stem}.target{self.target_id}.pre.pt")
            import torch

            torch.save(snapshot, filename)
            self.emit(
                "physical_snapshot",
                target_id=self.target_id,
                path=str(filename),
                scope=snapshot["scope"],
                copied_tensor_payload_bytes=snapshot["copied_tensor_payload_bytes"],
                physical_state_replay_qualified=False,
            )
        return metadata

    def compute_logits(self, original, hidden_states, *args, **kwargs):
        result = original(hidden_states, *args, **kwargs)
        if self.in_sample and self.current is not None and self.current["record"]:
            top = result.topk(min(4, result.shape[-1]), dim=-1)
            self.logits = {
                "argmax": _host(result.argmax(dim=-1)),
                "ids": _host(top.indices),
                "values": _host(top.values),
            }
        return result

    def sample(self, original, hidden_states, batch, grammar_output):
        self.in_sample = True
        self.logits = None
        try:
            result = original(hidden_states, batch, grammar_output)
        finally:
            self.in_sample = False
        if self.current is None or not self.current["record"]:
            return result
        if self.logits is None:
            raise RuntimeError("Target sample was not connected to a compute_logits invocation")
        output, counts, rejected = result
        sampled, counts = _host(output.sampled_token_ids), _host(counts)
        acceptance = _host(batch.tree_acceptance)
        argmax = self.logits["argmax"]
        indices = _host(batch.logits_indices)
        for index, row in enumerate(self.current["rows"]):
            path = [] if acceptance is None else acceptance["path_node_ids"][index]
            row["token_links"] = target_token_links(row, sampled[index][: counts[index]], path, argmax, indices)
        self.sample_event_seq = self.emit(
            "sample",
            target_id=self.target_id,
            rows=self.current["rows"],
            sampled_token_ids=sampled,
            num_sampled=counts,
            num_rejected=_host(rejected),
            acceptance=acceptance,
            target_top4=self.logits,
        )
        return result

    def commit(self, original, idx_mapping, *args, **kwargs):
        current = self.current
        result = original(idx_mapping, *args, **kwargs)
        if current is not None and current["record"]:
            slots = _host(idx_mapping)
            if slots != [row["slot"] for row in current["rows"]]:
                raise RuntimeError("Native commit indices do not belong to the sampled Target invocation")
            states, model = self.runner.req_states, self.runner.model_state
            self.emit(
                "commit",
                target_id=current["target_id"],
                sample_event_seq=self.sample_event_seq,
                slots=slots,
                computed_prefix_after=_host(states.num_computed_tokens.gpu[idx_mapping]),
                total_len_after=_host(states.total_len.gpu[idx_mapping]),
                last_sampled_tokens=_host(states.last_sampled_tokens[idx_mapping]),
                previous_path=_host(model._tree_prev_path[idx_mapping]),
                previous_num_sampled=_host(model._tree_prev_num_sampled[idx_mapping]),
            )
        return result

    def propose(self, original, batch, *args, **kwargs):
        result = original(batch, *args, **kwargs)
        self.proposal_id += 1
        return result

    def publish(self, original, batch, draft_tokens):
        result = original(batch, draft_tokens)
        handler = self.runner.draft_tokens_handler
        for index, req_id in enumerate(batch.req_ids[: batch.num_reqs]):
            slot = int(batch.idx_mapping_np[index])
            pending = handler._draft_tokens_by_req.get(req_id)
            # The native handler stores a width or (array, pending-copy).
            count = pending if type(pending) is int else len(pending[0]) if pending is not None else 0
            self.publications[req_id] = {
                "proposal_id": self.proposal_id,
                "target_id_producing_proposal": self.target_id,
                "slot": slot,
                "slot_generation": self.slot_generations.get(slot),
                "published_nonroot_nodes": count,
            }
        if self.current is not None and self.current["record"]:
            self.emit("publication", target_id=self.target_id, publications=dict(self.publications))
        return result


def snapshot_live_target_state(runner, batch, metadata):
    """Capture actual allocated active pages, not an alleged prefix-only S0.

    This is raw causal evidence. It is NOT by itself a trusted full engine
    replay: request/scheduler state and operator workspaces also need a replay
    inventory. Unused padding bytes are not compared as model state.
    """
    import torch

    from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import iter_unique_kv_cache_tensors

    snapshots, block_ownership = {}, {}
    draft_names = set(runner.speculator.draft_attn_layer_names)
    context = runner.compilation_config.static_forward_context
    for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        table = runner.block_tables.block_tables[group_id].gpu
        allocated_rows = []
        for slot in batch.idx_mapping_np[: batch.num_reqs]:
            count = int(runner.block_tables.num_blocks.np[group_id, slot])
            if not 0 <= count <= table.shape[1]:
                raise RuntimeError("Native block ownership exceeds the actual table")
            allocated_rows.append(table[int(slot), :count].detach().cpu())
        if not allocated_rows:
            raise RuntimeError("A physical snapshot requires an active Target request")
        pages = torch.unique(torch.cat(allocated_rows).to(torch.long))
        block_ownership[group_id] = [row.clone() for row in allocated_rows]
        for layer_name in group.layer_names:
            if layer_name in draft_names:
                continue
            layer = context.get(layer_name)
            if layer is None:
                raise RuntimeError(f"Missing live Target cache binding: {layer_name}")
            for cache_index, cache in enumerate(iter_unique_kv_cache_tensors(layer.kv_cache)):
                if pages.numel() == 0:
                    raise RuntimeError(f"Target cache has no readable active page: {layer_name}")
                if bool(((pages < 0) | (pages >= cache.shape[0])).any()):
                    raise RuntimeError(f"Allocated Target page exceeds the actual cache: {layer_name}")
                snapshots[f"{group_id}:{layer_name}:{cache_index}"] = {
                    "shape": tuple(cache.shape),
                    "stride": tuple(cache.stride()),
                    "page_ids": pages,
                    # Padded Mamba pages may have a stride larger than their
                    # payload. Generic advanced indexing can materialize the
                    # whole cache. Copy only the explicitly allocated pages.
                    "values": torch.stack([cache[int(page)].detach().cpu().clone() for page in pages]),
                }
    opaque_metadata = []
    return {
        "scope": "pre-Target allocated live KV/GDN/conv pages and actual attention metadata; not full engine replay",
        "request_ids": list(batch.req_ids),
        "slot_indices": _host(batch.idx_mapping),
        "metadata": snapshot_metadata(metadata, opaque_metadata),
        "opaque_metadata": opaque_metadata,
        "allocated_block_ownership": block_ownership,
        "request_state": {
            "num_computed_tokens": _host(runner.req_states.num_computed_tokens.gpu[batch.idx_mapping]),
            "total_len": _host(runner.req_states.total_len.gpu[batch.idx_mapping]),
            "last_sampled_tokens": _host(runner.req_states.last_sampled_tokens[batch.idx_mapping]),
            "previous_path": _host(runner.model_state._tree_prev_path[batch.idx_mapping]),
            "previous_num_sampled": _host(runner.model_state._tree_prev_num_sampled[batch.idx_mapping]),
            "accepted_state_cursor": _host(runner.model_state.num_accepted_tokens_gpu[batch.idx_mapping]),
        },
        "cache_pages": snapshots,
        "physical_state_replay_qualified": False,
    }


def snapshot_metadata(value, opaque, path="metadata", copier=None):
    """Preserve tensors and explicit enum values; list uncopyable runtime state."""
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, Enum):
        return {"enum_type": type(value).__name__, "name": value.name, "value": value.value}
    if hasattr(value, "detach"):
        return copier(value) if copier is not None else value.detach().cpu().clone()
    if dataclasses.is_dataclass(value):
        return {
            field.name: snapshot_metadata(getattr(value, field.name), opaque, f"{path}.{field.name}", copier)
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): snapshot_metadata(item, opaque, f"{path}.{key}", copier) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [snapshot_metadata(item, opaque, f"{path}[{index}]", copier) for index, item in enumerate(value)]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, set) and all(type(item) in (int, str) for item in value):
        return sorted(value, key=lambda item: (type(item).__name__, item))
    description = {"path": path, "opaque_type": f"{type(value).__module__}.{type(value).__name__}"}
    opaque.append(description)
    return {**description, "independent_copy_supported": False}


def install_target_commit_trace(
    worker,
    *,
    output_dir,
    max_output_offset=96,
    snapshot_target_ids=(),
    snapshot_byte_limit=256 << 20,
    layer0_target2=False,
    layer0_byte_limit=16 << 20,
    projection_operands=False,
):
    """Collective-RPC entry; install only in a fresh synchronous eager engine."""
    runner = worker.model_runner
    config = runner.vllm_config
    if not config.model_config.enforce_eager or config.scheduler_config.async_scheduling:
        raise ValueError("The causal trace is restricted to synchronous eager execution")
    if config.parallel_config.pipeline_parallel_size != 1 or runner.tree_shape is None:
        raise ValueError("The causal trace requires one pipeline stage and the actual tree runtime")
    if runner.req_states.req_id_to_index or hasattr(runner, "_target_commit_trace"):
        raise ValueError("Install once before the first request enters this diagnostic engine")
    if layer0_target2 and (set(snapshot_target_ids) != {2} or config.parallel_config.tensor_parallel_size != 2):
        raise ValueError("Layer0 observation needs the same Target2 committed-read snapshot and both TP ranks")
    if projection_operands and not layer0_target2:
        raise ValueError("Projection operands require the complete layer0/Target2 diagnostic")
    rank = worker.rank
    trace = TargetCommitTrace(
        runner,
        Path(output_dir) / f"target_commit.rank{rank}.jsonl",
        max_output_offset=max_output_offset,
        snapshot_target_ids=snapshot_target_ids,
        snapshot_byte_limit=snapshot_byte_limit,
        layer0_target2=layer0_target2,
        layer0_byte_limit=layer0_byte_limit,
        projection_operands=projection_operands,
    )
    trace.install()
    runner._target_commit_trace = trace
    return {"installed": True, "rank": rank, "trace": str(trace.path), "performance_run": False}


def replay_captured_projection(worker):
    """Explicit post-retirement operator phase; never changes an active request's state."""
    import torch

    runner = worker.model_runner
    trace = getattr(runner, "_target_commit_trace", None)
    observation = None if trace is None else trace.layer0_observation
    operands = None if observation is None else observation.projection_operands
    if runner.req_states.req_id_to_index or operands is None or not observation.finished:
        raise ValueError("Replay requires the completed explicit capture and no resident requests")
    torch.npu.synchronize()
    filename = trace.path.with_name(f"{trace.path.stem}.target2.outproj-replay.pt")
    if filename.exists():
        raise ValueError("Use a fresh projection replay file")
    result = operands.replay(drain=observation.drain)
    torch.save(result, filename)
    trace.emit(
        "projection_exact_apply_replay",
        target_id=2,
        path=str(filename),
        operator_local_replay_qualified=result["operator_local_replay_qualified"],
        controlled_M_sensitivity_confirmed=result["controlled_M_sensitivity_confirmed"],
        physical_state_replay_qualified=False,
    )
    return {
        "rank": worker.rank,
        "path": str(filename),
        "operator_local_replay_qualified": result["operator_local_replay_qualified"],
        "controlled_M_sensitivity_confirmed": result["controlled_M_sensitivity_confirmed"],
        "performance_run": False,
    }


def configure_causal_common_builder(worker):
    """Give untraced and traced native diagnostics the same existing Top64 G."""
    runner = worker.model_runner
    if runner.req_states.req_id_to_index or runner.speculator.adaptive_budget is not None:
        raise ValueError("Configure only an idle native diagnostic engine")
    builder = runner.speculator.tree_builder
    previous = builder.common_top64
    builder.common_top64 = True
    return {
        "rank": worker.rank,
        "previous_common_top64": previous,
        "actual_common_top64": builder.common_top64,
        "budget": runner.speculator.budget,
        "builder_source": builder.build.__func__.__code__.co_filename,
        "performance_run": False,
    }
