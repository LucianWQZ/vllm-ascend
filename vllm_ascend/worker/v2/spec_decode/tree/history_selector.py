# SPDX-License-Identifier: Apache-2.0
"""Optional request-local history selection for the MegaTree N24 frontier."""

import time
from dataclasses import dataclass

import torch

from vllm_ascend.ops.triton.spec_decode.tree.history_index_layout import (
    ENTRY_WIDTH,
    MAX_CONTEXT,
    TABLE_CAPACITY,
)
from vllm_ascend.ops.triton.spec_decode.tree.history_seed import FastHistoryIndex as HistoryIndex


@dataclass(frozen=True)
class HistorySelectionContext:
    request_slots: torch.Tensor
    root_positions: torch.Tensor
    all_token_ids: torch.Tensor
    prompt_lengths: torch.Tensor
    root_position_stride: int
    native_only: bool = False


class RequestLocalHistory:
    name = "history_direct_v1"
    supported_budgets = (24,)

    def __init__(self, max_requests: int, device: torch.device):
        if not 1 <= max_requests <= 8:
            raise ValueError("History selection supports one to eight native slots")
        allocated_before = int(torch.npu.memory_allocated(device))
        reserved_before = int(torch.npu.memory_reserved(device))
        # Allocate before pool planning. Ascend's profiler omits persistent
        # tensors created before load_model, so the worker explicitly charges
        # this isolated allocation (including conservative reserved slack).
        self.tables = torch.zeros((max_requests, TABLE_CAPACITY, ENTRY_WIDTH), dtype=torch.int32, device=device)
        self.last_positions = torch.full((max_requests,), -1, dtype=torch.int32, device=device)
        self.metrics = torch.zeros((max_requests, 13), dtype=torch.int32, device=device)
        storage_bytes = sum(t.untyped_storage().nbytes() for t in (self.tables, self.last_positions, self.metrics))
        allocated_delta = int(torch.npu.memory_allocated(device)) - allocated_before
        reserved_delta = int(torch.npu.memory_reserved(device)) - reserved_before
        if allocated_delta < storage_bytes:
            raise RuntimeError("History persistent allocation is absent from NPU allocator accounting")
        self.planner_reserve_bytes = max(storage_bytes, allocated_delta, reserved_delta)
        self.memory_accounting = dict(
            storage_bytes=storage_bytes,
            allocated_bytes_increase=allocated_delta,
            reserved_bytes_increase=reserved_delta,
            planner_reserve_bytes=self.planner_reserve_bytes,
            conservative_reserved_slack_bytes=self.planner_reserve_bytes - allocated_delta,
            basis=(
                "Reserve maximum of isolated persistent storage, allocated delta and reserved delta; "
                "reserved slack may be reused later, so this is conservative"
            ),
        )
        self.owners: dict[str, tuple[int, int]] = {}
        self.by_slot: dict[int, tuple[str, int]] = {}
        self.generations: dict[int, int] = {}
        self.admissions = self.retirements = 0
        self.admission_index_wall_s = 0.0
        self.admission_insert_probes = 0
        self.selection_request_rows: dict[str, int] = {}

    def on_admitted(self, request_id: str, slot: int, prompt) -> None:
        if request_id in self.owners or slot in self.by_slot or not 0 <= slot < self.tables.shape[0]:
            raise RuntimeError("History request owner or native slot was reused before retirement")
        prompt = list(map(int, prompt))
        if not 1 <= len(prompt) < MAX_CONTEXT:
            raise ValueError("History selection supports prompt lengths one to 2047")
        begin = time.perf_counter()
        probes = self._seed(slot, prompt)
        generation = self.generations.get(slot, 0) + 1
        self.generations[slot] = generation
        self.owners[request_id] = (slot, generation)
        self.by_slot[slot] = (request_id, generation)
        self.admission_index_wall_s += time.perf_counter() - begin
        self.admission_insert_probes += probes
        self.admissions += 1

    def _seed(self, slot, prompt, *, hints=None):
        copy = self.name == "history_pair15_v1"
        # Only the private table may use proposed successors. Device state,
        # positions and the committed prefix always refer to the actual prompt.
        index = HistoryIndex(prompt if hints is None else hints, decline_conflicts=copy, prefix_hints=copy)
        cpu = torch.frombuffer(index.table, dtype=torch.int32).view(TABLE_CAPACITY, ENTRY_WIDTH)
        # Keep the source storage alive through this existing blocking copy.
        # All admission construction and transfer time remains in hot service.
        self.tables[slot].copy_(cpu)
        self.last_positions[slot].fill_(len(prompt) - 1)
        return index.insert_probes

    def on_removed(self, request_id: str) -> None:
        owner = self.owners.pop(request_id, None)
        if owner is None:
            return
        slot, generation = owner
        if self.by_slot.get(slot) != (request_id, generation):
            raise RuntimeError("History retirement owner generation mismatch")
        del self.by_slot[slot]
        self.retirements += 1

    def context(self, batch, req_states, positions, root_position_stride: int):
        for row, request_id in enumerate(batch.req_ids):
            owner = self.owners.get(request_id)
            if owner is None or owner[0] != int(batch.idx_mapping_np[row]):
                raise RuntimeError("History proposal does not belong to its live native slot")
        return HistorySelectionContext(
            request_slots=batch.idx_mapping,
            root_positions=positions,
            all_token_ids=req_states.all_token_ids.gpu,
            prompt_lengths=req_states.prompt_len.gpu,
            root_position_stride=root_position_stride,
        )

    def build(self, candidate_ids, values, slots, roots, output, context):
        if context is None:
            raise RuntimeError("History selection requires a live proposal context")
        from vllm_ascend.ops.triton.spec_decode.tree.history_direct import build_history_frontier

        result = build_history_frontier(
            candidate_ids.contiguous(),
            values,
            slots,
            output,
            tables=self.tables,
            last_positions=self.last_positions,
            all_token_ids=context.all_token_ids,
            request_slots=context.request_slots,
            root_positions=context.root_positions,
            roots=roots,
            prompt_lengths=context.prompt_lengths,
            metrics=self.metrics,
            root_position_stride=context.root_position_stride,
        )
        self.note_selection(self.name, 24, candidate_ids.shape[0])
        return result

    def note_selection(self, selector: str, budget: int, requests: int) -> None:
        key = f"{selector}/N{budget}"
        self.selection_request_rows[key] = self.selection_request_rows.get(key, 0) + requests

    def status(self, *, include_device_metrics: bool = False) -> dict:
        return dict(
            selector=self.name,
            supported_budgets=list(self.supported_budgets),
            index_bytes=self.tables.numel() * self.tables.element_size(),
            persistent_storage_bytes=sum(
                t.numel() * t.element_size() for t in (self.tables, self.last_positions, self.metrics)
            ),
            memory_accounting=dict(self.memory_accounting),
            initialized_before_pool_planning=True,
            live_owners=len(self.owners),
            admissions=self.admissions,
            retirements=self.retirements,
            max_slot_generation=max(self.generations.values(), default=0),
            admission_index_wall_s=self.admission_index_wall_s,
            admission_insert_probes=self.admission_insert_probes,
            selection_request_rows=dict(self.selection_request_rows),
            device_work_metrics=self.metrics.cpu().tolist() if include_device_metrics else None,
        )
