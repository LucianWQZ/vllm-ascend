# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental DFlash2 fixed binary BFS; device/quality validation pending."""

from vllm_ascend.ops.triton.spec_decode.tree.fixed_binary_bfs import FixedBinaryBFS
from vllm_ascend.worker.v2.spec_decode.tree.mega_tree_builder import DFlash2MegaTreeBuilder


class DFlash2BinaryTreeBuilder(DFlash2MegaTreeBuilder):
    def __init__(self, model, *, capabilities, adaptive_budget):
        if adaptive_budget is None:
            raise ValueError("Binary BFS DEV requires an explicit continuous controller")
        super().__init__(model, common_top64=True, adaptive_budget=adaptive_budget, capabilities=capabilities)
        self.binary = FixedBinaryBFS(capabilities, self.predecessor_codebook.device)

    def build(self, candidate_ids, unary_logits, draft_hidden, root_token_ids, out):
        controller = self.adaptive_budget
        if controller is not None and controller.active is None:
            raise RuntimeError("Binary BFS build without a frozen proposal")
        # Native dummy profiling temporarily detaches the controller. It must
        # exercise a real legal builder shape without creating a publication.
        budget = min(self.binary.capabilities.budgets) if controller is None else controller.active.budget
        values, slots = self.sorted_child_scores(candidate_ids, unary_logits, draft_hidden, root_token_ids)
        tree = self.binary.build(candidate_ids.contiguous(), values, slots, out, budget)
        if controller is not None:
            controller.mark_built(candidate_ids.shape[0], out.tokens.shape[1])
        return tree
