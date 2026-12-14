# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""N15 adapter with the existing stateless ownership and paid runtime reserve."""

from vllm_ascend.worker.v2.spec_decode.tree.temperature_selector import (
    ConditionalTemperatureSelector,
)


class ConditionalExecutionIdentity15Selector(ConditionalTemperatureSelector):
    name = "conditional_execution_identity_v1"
    supported_budgets = (15,)

    def __init__(self, max_requests, device, *, calibrate=False):
        if calibrate is not False:
            raise ValueError("Execution identity15 requires calibrate=False")
        super().__init__(max_requests, device, calibrate=False)

    def build(self, candidate_ids, values, slots, roots, output, context):
        if context is not self._context:
            raise RuntimeError("Execution identity15 lacks its proposal context")
        from vllm_ascend.ops.triton.spec_decode.tree.execution_identity15 import (
            build_lean_execution_identity15,
        )

        result = build_lean_execution_identity15(candidate_ids.contiguous(), values, slots, output)
        self.note_selection(self.name, 15, candidate_ids.shape[0])
        return result
