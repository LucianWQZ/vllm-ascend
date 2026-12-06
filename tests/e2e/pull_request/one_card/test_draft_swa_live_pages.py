# SPDX-License-Identifier: Apache-2.0
"""Actual gather + old/new Draft TND SWA FIA; no model/performance claim."""

from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def native_ops():
    torch = pytest.importorskip("torch")
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real Ascend NPU")
    from vllm_ascend.attention import attention_v1
    from vllm_ascend.attention.attention_mask import AttentionMaskBuilder

    return torch, torch_npu, attention_v1, AttentionMaskBuilder


@pytest.mark.parametrize("rows", [1, 4, 8])
@pytest.mark.parametrize("zero_tail_page", [False, True])
def test_draft_swa_compact_matches_original_bits(native_ops, monkeypatch, rows, zero_tail_page):
    torch, torch_npu, attention, mask_builder = native_ops
    generator = torch.Generator(device="cpu").manual_seed(128416)
    pages, block_size, kv_heads, heads, dim = 32, 128, 4, 16, 128
    dtype, device = torch.bfloat16, torch.device("npu")

    def random(shape):
        return (torch.randn(shape, generator=generator, device="cpu") * 0.05).to(device=device, dtype=dtype)

    def same_bits(left, right):
        assert left.shape == right.shape and left.dtype == right.dtype
        if left.numel():
            assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))

    # K/V share an allocation with an untouched foreign page between them.
    # Every inner page is contiguous; only the outer page stride has padding.
    pool = random((pages, 3, block_size, kv_heads * dim))
    key, value = pool[:, 0], pool[:, 2]
    before = pool.clone()
    assert not key.is_contiguous() and key.stride() == value.stride()
    table_cpu = torch.tensor([[0, row % 3, row + 7] for row in range(rows)], dtype=torch.int32)
    if zero_tail_page:
        table_cpu[:, 2] = 0  # Page zero is valid, including unused table tails.
    table = table_cpu.to(device)
    original_table = table.clone()
    widths = ([1, 3, 5, 16] * 2)[:rows]
    q_ends, total = [], 0
    for width in widths:
        total += width
        q_ends.append(total)
    query = random((total, heads, dim))
    # A partial second page is consumed; the third page is never consumed.
    kv_lens = [block_size + 1 + row * 5 for row in range(rows)]
    metadata = SimpleNamespace(causal=False, actual_seq_lengths_q=q_ends)
    impl = object.__new__(attention.AscendAttentionBackendImpl)
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        speculative_config=SimpleNamespace(enforce_eager=True),
        quant_config=None,
    )
    impl.sinks, impl.sliding_window = None, 16
    impl.use_bnsd_kv_cache, impl.enable_c8_quant = False, False
    impl.kv_cache_dtype = dtype
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, kv_heads, dim
    # The production proxy requires a live model forward context. This isolated
    # helper fixture supplies those two inputs without instantiating a model.
    monkeypatch.setattr(attention, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False, capturing=False))
    dense_key, dense_value, dense_table = impl._draft_swa_live_pages(
        query, key, value, table, block_size, metadata, kv_lens
    )
    assert dense_key is not key and dense_key.shape[0] == rows * 3
    for index, page in enumerate(table_cpu.flatten().tolist()):
        same_bits(dense_key[index], key[page])
        same_bits(dense_value[index], value[page])
    expected = torch.arange(rows * 3, dtype=table_cpu.dtype).view_as(table_cpu)
    expected = torch.where((table_cpu >= 0) & (table_cpu < pages), expected, table_cpu)
    same_bits(dense_table, expected.to(device))
    kwargs = dict(
        query=query,
        atten_mask=mask_builder(device).get_splitfuse_attn_mask(),
        input_layout="TND",
        block_size=block_size,
        actual_seq_lengths=q_ends,
        actual_seq_lengths_kv=kv_lens,
        num_key_value_heads=kv_heads,
        num_heads=heads,
        scale=dim**-0.5,
        sparse_mode=4,
        pre_tokens=15,
        next_tokens=15,
    )
    original, _ = torch_npu.npu_fused_infer_attention_score(key=key, value=value, block_table=table, **kwargs)
    compact, _ = torch_npu.npu_fused_infer_attention_score(
        key=dense_key, value=dense_value, block_table=dense_table, **kwargs
    )
    assert torch.equal(original, compact), (original.float() - compact.float()).abs().max().item()
    same_bits(original, compact)
    same_bits(pool, before)
    same_bits(table, original_table)
