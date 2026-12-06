# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real native24 builder/kernel fields; no model weights or performance claim."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

FIELDS = ("tokens", "depths", "parents", "num_nodes", "visibility", "first_child", "next_sibling")


def assert_tree(data, ids):
    for request, count in enumerate(data["num_nodes"]):
        assert count == 24
        parents, depths = data["parents"][request], data["depths"][request]
        children = {node: set() for node in range(count + 1)}
        for slot in range(count):
            node, parent = slot + 1, parents[slot]
            assert 0 <= parent < node
            assert depths[slot] == (1 if parent == 0 else depths[parent - 1] + 1)
            assert 1 <= depths[slot] <= 15
            assert data["tokens"][request][slot] in ids[request][depths[slot] - 1]
            children[parent].add(node)
            ancestors, cursor = {node}, parent
            while cursor:
                ancestors.add(cursor)
                cursor = parents[cursor - 1]
            assert data["visibility"][request][slot] == [column + 1 in ancestors for column in range(count)]
        first, sibling = data["first_child"][request], data["next_sibling"][request]
        assert sibling[0] == -1
        for parent in range(count + 1):
            cursor, seen = first[parent], set()
            while cursor != -1:
                assert 1 <= cursor <= count and cursor not in seen
                assert parents[cursor - 1] == parent
                seen.add(cursor)
                cursor = sibling[cursor]
            assert seen == children[parent]


@pytest.mark.parametrize("rows", (1, 4, 8))
@pytest.mark.parametrize("pattern", ("varied", "ties"))
def test_native24_real_builder_matches_native_fields(rows, pattern):
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an actual Ascend NPU")
    from vllm_ascend.ops.triton.spec_decode.tree import adaptive_tree, mega_tree
    from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout
    from vllm_ascend.worker.v2.spec_decode.tree.mega_tree_builder import DFlash2MegaTreeBuilder

    device = torch.device("npu")
    ids = torch.arange(rows * 15 * 64, device=device, dtype=torch.int64).reshape(rows, 15, 64)
    root = torch.arange(rows * 15 * 64, rows * 15 * 64 + rows, device=device, dtype=torch.int64)

    def values(shape, dtype):
        if pattern == "ties":
            return torch.zeros(shape, dtype=dtype, device=device)
        return ((torch.arange(math.prod(shape), device=device) % 29 - 14) / 64).reshape(shape).to(dtype)

    # Identity projection supplies synthetic rank-256 hidden states. Transition
    # packing, BF16 scoring, log_softmax and Top64 use the real production code.
    selector = SimpleNamespace(
        predecessor_codebook=values((rows * 15 * 64 + rows, 256), torch.bfloat16),
        successor_codebook=values((rows * 15 * 64 + rows, 256), torch.bfloat16),
        hidden_projection=torch.nn.Identity(),
    )
    builder = DFlash2MegaTreeBuilder(
        SimpleNamespace(model=SimpleNamespace(candidate_selector=selector)), common_top64=True
    )

    def allocate(count):
        def field(shape, dtype):
            return torch.full(shape, True if dtype == torch.bool else -777, dtype=dtype, device=device)

        return TreeLayout(
            tokens=field((count, 24), torch.int64),
            depths=field((count, 24), torch.int32),
            parents=field((count, 24), torch.int32),
            num_nodes=field((count,), torch.int32),
            visibility=field((count, 24, 24), torch.bool),
            first_child=field((count, 25), torch.int32),
            next_sibling=field((count, 25), torch.int32),
        )

    actual = allocate(rows)
    with patch.object(
        adaptive_tree, "build_tree_from_sorted_child_scores", wraps=adaptive_tree.build_tree_from_sorted_child_scores
    ) as call:
        result = builder.build(
            ids, values((rows, 15, 64), torch.float32), values((rows, 15, 256), torch.bfloat16), root, actual
        )
    assert result is actual and builder.adaptive_budget is None
    call.assert_called_once()
    assert call.call_args.kwargs == {"selection_budget": 24}
    candidate_ids, scores, slots, supplied_layout = call.call_args.args
    assert supplied_layout is actual
    expected = allocate(rows)
    # Exact same sorted child tensor objects, independently consumed by the
    # original native best-first implementation, without the adaptive wrapper.
    mega_tree.build_tree_from_sorted_child_scores(candidate_ids, scores, slots, expected)
    torch.npu.synchronize()
    for name in FIELDS:
        assert torch.equal(getattr(actual, name), getattr(expected, name)), name
    host = {name: getattr(actual, name).cpu().tolist() for name in FIELDS}
    assert_tree(host, ids.cpu().tolist())
    for request in range(rows):
        single = allocate(1)
        mega_tree.build_tree_from_sorted_child_scores(
            candidate_ids[request : request + 1].contiguous(),
            scores[request : request + 1].contiguous(),
            slots[request : request + 1].contiguous(),
            single,
        )
        for name in FIELDS:
            assert torch.equal(getattr(actual, name)[request : request + 1], getattr(single, name)), name
