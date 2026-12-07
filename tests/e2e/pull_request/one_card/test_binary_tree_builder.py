# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Actual Ascend binary BFS fields/scoring; no model or performance claim."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

FIELDS = ("tokens", "depths", "parents", "num_nodes", "visibility", "first_child", "next_sibling")


@pytest.mark.parametrize("rows", (1, 2, 8))
@pytest.mark.parametrize("pattern", ("varied", "ties"))
def test_binary_bfs_real_scoring_and_buffer_reuse(rows, pattern):
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an assigned actual Ascend device")
    from vllm_ascend.worker.v2.spec_decode.tree.binary_template import binary_bfs_reference
    from vllm_ascend.worker.v2.spec_decode.tree.binary_tree_builder import DFlash2BinaryTreeBuilder
    from vllm_ascend.worker.v2.spec_decode.tree.calibration_profile import tree_backend
    from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout

    device, capacity = torch.device("npu"), 48
    ids = torch.arange(rows * 15 * 64, device=device, dtype=torch.int64).reshape(rows, 15, 64)
    root = torch.arange(rows * 15 * 64, rows * 15 * 64 + rows, device=device, dtype=torch.int64)

    def values(shape, dtype):
        if pattern == "ties":
            return torch.zeros(shape, dtype=dtype, device=device)
        return ((torch.arange(math.prod(shape), device=device) % 29 - 14) / 64).reshape(shape).to(dtype)

    selector = SimpleNamespace(
        predecessor_codebook=values((rows * 15 * 64 + rows, 256), torch.bfloat16),
        successor_codebook=values((rows * 15 * 64 + rows, 256), torch.bfloat16),
        hidden_projection=torch.nn.Identity(),
    )
    controller = SimpleNamespace(active=SimpleNamespace(budget=24), mark_built=lambda *args: None)
    builder = DFlash2BinaryTreeBuilder(
        SimpleNamespace(model=SimpleNamespace(candidate_selector=selector)),
        capabilities=tree_backend("fixed_binary_bfs").capabilities(capacity),
        adaptive_budget=controller,
    )

    def field(shape, dtype):
        return torch.full(shape, True if dtype == torch.bool else -777, dtype=dtype, device=device)

    layout = TreeLayout(
        tokens=field((rows, capacity), torch.int64),
        depths=field((rows, capacity), torch.int32),
        parents=field((rows, capacity), torch.int32),
        num_nodes=field((rows,), torch.int32),
        visibility=field((rows, capacity, capacity), torch.bool),
        first_child=field((rows, capacity + 1), torch.int32),
        next_sibling=field((rows, capacity + 1), torch.int32),
    )
    template_ids = {
        budget: tuple(id(tensor) for tensor in tensors) for budget, tensors in builder.binary.templates.items()
    }
    unary, hidden = values((rows, 15, 64), torch.float32), values((rows, 15, 256), torch.bfloat16)
    real_score = builder.sorted_child_scores
    for budget in (24, 15, 24):
        controller.active.budget = budget
        scored = []

        def capture_scores(*args, scored=scored):
            result = real_score(*args)
            scored.append(result)
            return result

        with patch.object(builder, "sorted_child_scores", side_effect=capture_scores) as score:
            assert builder.build(ids, unary, hidden, root, layout) is layout
        score.assert_called_once()
        _, sorted_slots = scored[0]
        torch.npu.synchronize()
        host_ids, host_slots = ids.cpu().tolist(), sorted_slots.cpu().tolist()
        actual = {name: getattr(layout, name).cpu().tolist() for name in FIELDS}
        for request in range(rows):
            expected = binary_bfs_reference(host_ids[request], host_slots[request], budget, capacity)
            for name in FIELDS:
                assert actual[name][request] == expected[name], (rows, pattern, budget, request, name)
        assert template_ids == {
            budget: tuple(id(tensor) for tensor in tensors) for budget, tensors in builder.binary.templates.items()
        }
