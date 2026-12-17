# SPDX-License-Identifier: Apache-2.0
"""Narrow N15 adapter: shared owner/generation lifecycle with an independent dispatch."""

from .history_selector import RequestLocalHistory


class RequestLocalHistory15(RequestLocalHistory):
    supported_budgets = (15,)

    def build(self, candidate_ids, values, slots, roots, output, context):
        if context is None:
            raise RuntimeError("History selection requires a live proposal context")
        from vllm_ascend.ops.triton.spec_decode.tree.history_direct15 import build_history_frontier15

        result = build_history_frontier15(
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
            gated=self.name == "history_pair15_v1",
        )
        self.note_selection(self.name, 15, candidate_ids.shape[0])
        return result
