# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish synchronous tree proposals independently of draft-chain depth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator
    from vllm_ascend.worker.v2.states import AscendRequestState


class TreeDraftTokensHandler(DraftTokensHandler):
    """Publish the full tree budget from device request state."""

    def __init__(
        self,
        device: torch.device,
        req_states: AscendRequestState,
        speculator: AscendDFlash2TreeSpeculator | None = None,
    ) -> None:
        super().__init__(device)
        self.req_states = req_states
        self.speculator = speculator
        self._pending_counts: dict[str, tuple[int, int, int]] = {}
        controller = None if speculator is None else speculator.adaptive_budget
        self._publication_matches = getattr(controller, "publication_matches", None)
        if speculator is not None:
            speculator.tree_draft_tokens_handler = self

    def set_draft_tokens(self, input_batch: InputBatch, draft_tokens: torch.Tensor) -> None:
        controller = None if self.speculator is None else self.speculator.adaptive_budget
        if controller is not None:
            try:
                decision = controller.publish(
                    input_batch,
                    self.req_states.req_id_to_index,
                    skipped=draft_tokens.shape[1] == 0,
                )
                for req, slot in zip(decision.request_ids, decision.slots):
                    self._draft_tokens_by_req[req] = decision.budget
                    self._pending_counts[req] = (decision.budget, slot, decision.generation)
                return
            except Exception:
                controller.abort()
                raise
        if draft_tokens.shape[1] == 0:
            # Preserve the upstream skip_drafts contract instead of publishing
            # the previous tree's selected nodes at the output-length boundary.
            super().set_draft_tokens(input_batch, draft_tokens)
            return
        # MRV2 passes only K columns after #57053. The completed tree proposal
        # is already in request state, where storage retains its B-column width.
        tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
        super().set_draft_tokens(input_batch, tokens)

    def get_draft_tokens(self) -> DraftTokenIds | None:
        controller = None if self.speculator is None else self.speculator.adaptive_budget
        if controller is not None:
            try:
                for req, (budget, slot, generation) in self._pending_counts.items():
                    if (
                        self.req_states.req_id_to_index.get(req) != slot
                        or self._draft_tokens_by_req.get(req) != budget
                        or not (
                            self._publication_matches(req, budget, slot, generation)
                            if self._publication_matches is not None
                            else generation == controller.generation
                        )
                    ):
                        raise RuntimeError("AMTB publication changed before scheduler consumption")
                result = super().get_draft_tokens()
                if result is not None and getattr(
                    getattr(self.speculator, "tree_config", None), "amtb_live_reclaim", False
                ):
                    result.draft_capacity_limited = controller.draft_capacity_limited
                self._pending_counts.clear()
                return result
            except Exception:
                controller.abort()
                raise
        return super().get_draft_tokens()

    def discard(self, req_id: str) -> None:
        self._pending_counts.pop(req_id, None)
        super().discard(req_id)
