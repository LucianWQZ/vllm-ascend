# SPDX-License-Identifier: Apache-2.0
"""Same-input indexed/direct state diagnostic; never a performance benchmark."""

from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def native_ops():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real Ascend NPU")
    from vllm_ascend.ops.gdn import _verify_gdn_tree_indexed
    from vllm_ascend.ops.gdn_attn_builder import AscendGDNAttentionMetadataBuilder, _pack_tree_rows_to_tokens
    from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import compute_tree_init_state_indices

    return (
        torch,
        AscendGDNAttentionMetadataBuilder._build_tree_verify_plan,
        _pack_tree_rows_to_tokens,
        compute_tree_init_state_indices,
        _verify_gdn_tree_indexed,
        npu_recurrent_gated_delta_rule_tree_triton,
    )


@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("rows,nk,nv,dim", [(1, 2, 4, 16), (4, 8, 24, 128), (8, 2, 4, 16)])
def test_current16_matches_indexed_full_state(native_ops, state_dtype, rows, nk, nv, dim):
    torch, build_plan, pack, init_pages, indexed, direct = native_ops
    generator = torch.Generator(device="cpu").manual_seed(25149)
    dtype = getattr(torch, state_dtype)
    page_count = rows * 49 + 2

    def random(shape, output_dtype=torch.bfloat16):
        return (torch.randn(shape, generator=generator, device="cpu") * 0.05).to(device="npu", dtype=output_dtype)

    def same_bits(a, b):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.numel():
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    # Disjoint, non-contiguous per-request pages. Boundary pages are unowned.
    physical = (torch.randperm(rows * 49, generator=generator) + 1).to(device="npu", dtype=torch.int32).view(rows, 49)
    parents = torch.tensor([[(node - 1) // 2 for node in range(1, 49)]] * rows, dtype=torch.int32, device="npu")
    initial = random((page_count, nv, dim, dim), dtype)
    initial[0].fill_(-17)
    initial[-1].fill_(19)
    states = [initial.clone(), initial.clone()]
    builder = SimpleNamespace(spec_tree_slots=49, use_full_cuda_graph=False)
    previous_width = 49

    # First narrow step reads previous pages 33/49; later steps exercise both
    # directions and must not retain a prior None-plan or prior packed prefix.
    for width in (16, 33, 16, 25, 16, 49, 16):
        tokens = rows * width
        widths_cpu = torch.full((rows,), width, dtype=torch.int32, device="cpu")
        widths = widths_cpu.to(device="npu")
        cursors = [min(previous_width, 33 if row % 2 == 0 else 49) for row in range(rows)]
        cursor = torch.tensor(cursors, dtype=torch.int32, device="npu")
        num_nodes = torch.full((rows,), width - 1, dtype=torch.int32, device="npu")
        # Full49 gather must precede packing: a previous cursor can exceed16.
        init = pack(init_pages(physical, cursor, parents, num_nodes), widths_cpu, 49)
        packed = pack(physical, widths_cpu, 49)
        plans = [
            build_plan(builder, widths, packed, init, tokens),
            build_plan(builder, widths, packed, init, tokens, packed_row_widths_cpu=widths_cpu),
        ]
        assert plans[0] is not None
        assert (plans[1] is None) == (width == 16)
        query, key = random((tokens, nk, dim)), random((tokens, nk, dim))
        value = random((tokens, nv, dim))
        beta = random((tokens, nv))
        g = -random((tokens, nv), torch.float32).abs()
        lengths = torch.cat((torch.zeros(1, dtype=torch.int32, device="npu"), widths))
        before, outputs = [state.clone() for state in states], []
        for state, plan in zip(states, plans):
            if plan is not None:
                output = indexed(
                    query.unsqueeze(0),
                    key.unsqueeze(0),
                    value.unsqueeze(0),
                    g.unsqueeze(0),
                    beta.unsqueeze(0),
                    state,
                    packed,
                    scale=dim**-0.5,
                    plan=plan,
                    num_actual_tokens=tokens,
                )
            else:
                output = direct(
                    query,
                    key,
                    value,
                    state,
                    beta=beta,
                    g=g,
                    scale=dim**-0.5,
                    actual_seq_lengths=lengths,
                    ssm_state_indices=packed.reshape(-1)[:tokens],
                    init_state_indices=init.reshape(-1),
                )
            outputs.append(output)
        torch.npu.synchronize()
        same_bits(outputs[0], outputs[1])
        same_bits(states[0], states[1])
        untouched = torch.ones(page_count, dtype=torch.bool, device="npu")
        untouched[physical[:, :width].long().reshape(-1)] = False
        for state, old in zip(states, before):
            same_bits(state[untouched], old[untouched])
        previous_width = width
