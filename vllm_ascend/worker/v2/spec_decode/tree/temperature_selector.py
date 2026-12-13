# SPDX-License-Identifier: Apache-2.0
"""Stateless-score selector adapter; no history table or device allocation.

Host ownership checks bind each proposal to native live slots. They remain in
service wall time. The builder consumes this proposal's original Top64 rows.
"""


class ConditionalTemperatureSelector:
    name = "conditional_temperature_v1"
    supported_budgets = (24,)
    planner_reserve_bytes = 1024 * 1024

    def __init__(self, max_requests, device, *, calibrate=True):
        if type(max_requests) is not int or not 1 <= max_requests <= 8:
            raise ValueError("Conditional temperature supports one to eight native slots")
        if type(calibrate) is not bool:
            raise ValueError("Calibrate is a compile-time engineering-control boolean")
        self.calibrate = calibrate
        self.name = "conditional_temperature_v1" if calibrate else "conditional_execution_identity_v1"
        self.max_requests = max_requests
        self.owners, self.by_slot, self.generations = {}, {}, {}
        self.admissions = self.retirements = 0
        self.selection_request_rows = {}
        self._context = object()
        self.memory_accounting = dict(
            storage_bytes=0,
            allocated_bytes_increase=0,
            reserved_bytes_increase=0,
            planner_reserve_bytes=self.planner_reserve_bytes,
            conservative_reserved_slack_bytes=self.planner_reserve_bytes,
            non_allocator_runtime_reserve_bytes=self.planner_reserve_bytes,
            observed_cold_device_free_decrease_bytes=299008,
            basis=(
                "Both T1 and E0 explicitly pay1MiB per TP before KV conversion for observed299008B cold "
                "non-allocator device-free decrease plus margin; no tensor allocation is invented, and this is not a "
                "bound on every CANN transient peak"
            ),
        )

    def on_admitted(self, request_id, slot, prompt):
        if request_id in self.owners or slot in self.by_slot or not 0 <= slot < self.max_requests:
            raise RuntimeError("Conditional-temperature native slot reused before retirement")
        generation = self.generations.get(slot, 0) + 1
        self.generations[slot] = generation
        self.owners[request_id] = (slot, generation)
        self.by_slot[slot] = (request_id, generation)
        self.admissions += 1

    def on_removed(self, request_id):
        owner = self.owners.pop(request_id, None)
        if owner is None:
            return
        slot, generation = owner
        if self.by_slot.get(slot) != (request_id, generation):
            raise RuntimeError("Conditional-temperature retirement generation mismatch")
        del self.by_slot[slot]
        self.retirements += 1

    def context(self, batch, req_states, positions, root_position_stride):
        for row, request_id in enumerate(batch.req_ids):
            owner = self.owners.get(request_id)
            if owner is None or owner[0] != int(batch.idx_mapping_np[row]):
                raise RuntimeError("Conditional-temperature proposal lacks its live native owner")
        return self._context

    def build(self, candidate_ids, values, slots, roots, output, context):
        if context is not self._context:
            raise RuntimeError("Conditional-temperature build lacks its proposal context")
        from vllm_ascend.ops.triton.spec_decode.tree.conditional_temperature import (  # noqa: I001
            build_temperature_frontier,
            build_lean_execution_identity,
        )

        build = build_temperature_frontier if self.calibrate else build_lean_execution_identity
        result = build(candidate_ids.contiguous(), values, slots, output)
        self.note_selection(self.name, 24, candidate_ids.shape[0])
        return result

    def note_selection(self, selector, budget, requests):
        key = f"{selector}/N{budget}"
        self.selection_request_rows[key] = self.selection_request_rows.get(key, 0) + requests

    def status(self, *, include_device_metrics=False):
        return dict(
            selector=self.name,
            supported_budgets=list(self.supported_budgets),
            calibrate=self.calibrate,
            frozen_beta=0.642003059387207 if self.calibrate else 1.0,
            index_bytes=0,
            persistent_storage_bytes=0,
            memory_accounting=dict(self.memory_accounting),
            initialized_before_pool_planning=True,
            live_owners=len(self.owners),
            admissions=self.admissions,
            retirements=self.retirements,
            max_slot_generation=max(self.generations.values(), default=0),
            admission_index_wall_s=0.0,
            admission_insert_probes=0,
            selection_request_rows=dict(self.selection_request_rows),
            device_work_metrics=None,
            work_accounting=(
                "Each opened parent pays two Top64 logsumexp reductions and 128 exp operations "
                "in the fused builder; bounded functional operands count exact opened rows."
                if self.calibrate
                else "Compile-time raw-score engineering control; no normalization/history work."
            ),
            memory_accounting_scope=(
                "Tensor constructor/persistent storage0; explicit1MiB runtime allowance is deducted from "
                "real KV planning on both roles; untracked CANN high-water is not fully established"
            ),
            resource_revision="shared-runtime-reserve1MiB-v1",
        )
