# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MegaTree construction for the DFlash2 candidate lattice."""

from typing import TYPE_CHECKING

import torch

from vllm_ascend.worker.v2.spec_decode.tree.adaptive_budget import AdaptiveTreeBudget, ContinuousTreeBudget
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout

if TYPE_CHECKING:
    from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM


class DFlash2MegaTreeBuilder:
    """Project the DFlash2 hidden states and construct a tree on device."""

    def __init__(
        self,
        model: "DFlash2Qwen3ForCausalLM",
        *,
        common_top64: bool = False,
        adaptive_budget: AdaptiveTreeBudget | None = None,
        capabilities=None,
    ) -> None:
        self.common_top64 = common_top64
        self.adaptive_budget = adaptive_budget
        self.capabilities = capabilities
        self.allow_continuous_budget = isinstance(adaptive_budget, ContinuousTreeBudget)
        selector = model.model.candidate_selector
        self.predecessor_codebook = selector.predecessor_codebook
        self.successor_codebook = selector.successor_codebook
        self.hidden_projection = selector.hidden_projection
        for book in (self.predecessor_codebook, self.successor_codebook):
            if (
                book.device.type != "npu"
                or book.ndim != 2
                or book.shape[-1] != 256
                or book.dtype != torch.bfloat16
                or not book.is_contiguous()
            ):
                raise ValueError("MegaTree requires contiguous rank-256 BF16 codebooks on Ascend")

    def sorted_child_scores(self, candidate_ids, unary_logits, draft_hidden, root_token_ids):
        """Shared production scoring; selection algorithms consume the same rows."""
        from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import _compute_dflash2_transition_bias

        projected = self.hidden_projection(draft_hidden.flatten(0, 1)).view(*draft_hidden.shape[:-1], -1)
        corrections = _compute_dflash2_transition_bias(
            candidate_ids,
            projected.contiguous(),
            root_token_ids,
            self.predecessor_codebook,
            self.successor_codebook,
        )
        scores = corrections.float() + unary_logits.float().unsqueeze(2)
        return torch.topk(torch.log_softmax(scores, dim=-1), 64, dim=-1, sorted=True)

    def build(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        draft_hidden: torch.Tensor,
        root_token_ids: torch.Tensor,
        out: TreeLayout,
        *,
        node_selector=None,
        selection_context=None,
    ) -> TreeLayout:
        from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_dflash2_tree

        if self.common_top64 and getattr(selection_context, "native_only", False):
            if self.adaptive_budget is not None or out.tokens.shape[1] != 15 or node_selector is None:
                raise RuntimeError("Native fallback requires a fixed N15 proposal")
            node_selector.note_selection("native_top32", 15, candidate_ids.shape[0])
            # Fall through to the same scorer and builder used with AMTB off.
        elif self.common_top64:
            from vllm_ascend.ops.triton.spec_decode.tree.adaptive_tree import build_tree_from_sorted_child_scores

            values, slots = self.sorted_child_scores(candidate_ids, unary_logits, draft_hidden, root_token_ids)
            controller = self.adaptive_budget
            if controller is not None and controller.active is None:
                raise RuntimeError("AMTB tree build without a frozen proposal")
            budget = out.tokens.shape[1] if controller is None else controller.active.budget
            if (
                node_selector is not None
                and selection_context is not None
                and budget in node_selector.supported_budgets
            ):
                tree = node_selector.build(candidate_ids, values, slots, root_token_ids, out, selection_context)
            else:
                tree = build_tree_from_sorted_child_scores(
                    candidate_ids.contiguous(),
                    values,
                    slots,
                    out,
                    selection_budget=budget,
                    allow_continuous_budget=self.allow_continuous_budget,
                )
                if node_selector is not None and selection_context is not None:
                    node_selector.note_selection("native", budget, candidate_ids.shape[0])
            if controller is not None:
                controller.mark_built(candidate_ids.shape[0], out.tokens.shape[1])
            return tree
        # Ascend's unquantized GEMM expects a matrix during graph capture.
        projected = self.hidden_projection(draft_hidden.flatten(0, 1)).view(*draft_hidden.shape[:-1], -1)
        return build_dflash2_tree(
            candidate_ids.contiguous(),
            unary_logits.contiguous(),
            projected.contiguous(),
            root_token_ids.contiguous(),
            self.predecessor_codebook,
            self.successor_codebook,
            out,
        )
