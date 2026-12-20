# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

import torch.nn.functional as F

from vllm.models.mistral_large5.gfx906.bf16_gemv import bf16_linear
from vllm.models.mistral_large5.gfx906.gdp import expand_householder_updates, gdp_decode, last_update_rows
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.models.mistral_large5.gfx906.mxfp4_moe import (
    MAX_DECODE_PAIRS,
    mxfp4_expert_matmul,
    mxfp4_latent_experts_decode,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.models.mistral_large5.gfx906.sparse_mqa import (
    CACHE_ROW,
    causal_prefill_attention,
    gemm_index_scores,
    index_scores,
    request_index_keys,
    select_keys,
    sparse_attention,
    sparse_mqa_rows,
    write_rows,
)

DEVICE = "cuda"


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


@pytest.mark.parametrize("rows", [1, 3, 8, 16, 40])
@pytest.mark.parametrize("shape", [(1280, 3072), (3072, 768), (24, 3072), (65536, 3072)])
def test_bf16_linear_matches_fp32_matmul(rows, shape):
    torch.manual_seed(rows)
    weight = (torch.randn(*shape) * 0.02).to(torch.bfloat16).to(DEVICE)
    x = torch.randn(rows, shape[1], device=DEVICE)
    expected = x.double() @ weight.double().T
    actual = bf16_linear(x, weight)
    assert actual.dtype == torch.float32
    assert relative_error(actual, expected) < 1e-6


def random_experts(experts, latent, intermediate):
    w1 = torch.randint(0, 256, (experts, intermediate, latent // 2), dtype=torch.uint8, device=DEVICE)
    w2 = torch.randint(0, 256, (experts, latent, intermediate // 2), dtype=torch.uint8, device=DEVICE)
    w1_scale = torch.randint(118, 124, (experts, intermediate, latent // 32), dtype=torch.uint8, device=DEVICE)
    w2_scale = torch.randint(110, 122, (experts, latent, intermediate // 32), dtype=torch.uint8, device=DEVICE)
    return w1, w1_scale, w2, w2_scale


@pytest.mark.parametrize("tokens", [1, 2, 4, 16])
def test_mxfp4_decode_gemv_matches_tiled_kernel(tokens):
    torch.manual_seed(tokens)
    experts, latent, intermediate, top_k = 64, 768, 1024, 10
    assert tokens * top_k <= MAX_DECODE_PAIRS
    w1, w1_scale, w2, w2_scale = random_experts(experts, latent, intermediate)
    x = torch.randn(tokens, latent, device=DEVICE).to(torch.float16)
    topk_ids = torch.stack([torch.randperm(experts)[:top_k] for _ in range(tokens)]).int().to(DEVICE)
    sorted_ids, expert_ids, padded = moe_align_block_size(topk_ids, 16, experts)
    tiled = torch.empty(tokens * top_k, intermediate, dtype=torch.float32, device=DEVICE)
    mxfp4_expert_matmul(x, w1, w1_scale, tiled, sorted_ids, expert_ids, padded, top_k, topk_ids.numel(), 16)
    weights = torch.rand(tokens, top_k, device=DEVICE)
    actual = mxfp4_latent_experts_decode(x, topk_ids, weights, w1, w1_scale, w2, w2_scale, 16.0)
    hidden = torch.empty(tokens * top_k, intermediate, dtype=torch.float16, device=DEVICE)
    from vllm.models.mistral_large5.gfx906.mxfp4_moe import _mxfp4_gemv

    _mxfp4_gemv(x, w1, w1_scale, topk_ids.reshape(-1), hidden, top_k)
    assert relative_error(hidden, tiled) < 1e-3
    activated = torch.relu(16.0 * torch.tanh(tiled / 16.0)).square().to(torch.float16)
    second = torch.empty(tokens * top_k, latent, dtype=torch.float32, device=DEVICE)
    mxfp4_expert_matmul(
        activated, w2, w2_scale, second, sorted_ids, expert_ids, padded, 1, topk_ids.numel(), 16,
        topk_weights=weights.reshape(-1).contiguous(),
    )
    expected = second.view(tokens, top_k, latent).sum(1)
    assert relative_error(actual, expected) < 2e-3


def paged_cache(blocks: int, block_size: int):
    return torch.zeros(blocks, block_size, CACHE_ROW, dtype=torch.float16, device=DEVICE)


@pytest.mark.parametrize("lengths", [[100, 2048, 2049, 5000], [9000]])
def test_select_keys_picks_the_top_set_with_ties_to_lower_positions(lengths):
    torch.manual_seed(len(lengths))
    topk, width = 2048, max(lengths)
    scores = torch.randn(len(lengths), width, device=DEVICE)
    scores[:, ::7] = 0.25
    positions = torch.tensor([n - 1 for n in lengths], device=DEVICE)
    slots = torch.zeros(len(lengths), dtype=torch.int64, device=DEVICE)
    picks, counts = select_keys(scores, positions, slots, 0, topk)
    for row, n in enumerate(lengths):
        assert counts[row].item() == min(n, topk)
        chosen = picks[row, : counts[row]].long()
        if n <= topk:
            assert torch.equal(chosen.cpu(), torch.arange(n))
            continue
        assert torch.all(chosen[1:] > chosen[:-1])
        live = scores[row, :n]
        threshold = live.sort(descending=True).values[topk - 1]
        above = (live > threshold).nonzero().flatten()
        ties = (live == threshold).nonzero().flatten()
        expected = torch.cat([above, ties[: topk - above.numel()]]).sort().values
        assert torch.equal(chosen, expected)


def test_select_keys_ignores_padding_rows():
    scores = torch.randn(2, 4000, device=DEVICE)
    picks, counts = select_keys(
        scores, torch.tensor([3999, 3999], device=DEVICE), torch.tensor([-1, 5], device=DEVICE), 0, 2048
    )
    assert counts.tolist() == [0, 2048]


@pytest.mark.parametrize("splits", [1, 8])
@pytest.mark.parametrize("contexts,queries", [([0, 300], [40, 1]), ([2047, 5000, 3000], [1, 1, 1]), ([2000], [300])])
def test_paged_sparse_mqa_matches_reference(contexts, queries, splits):
    torch.manual_seed(sum(contexts) + sum(queries) + splits)
    topk, heads, block_size = 2048, 4, 256
    lengths = [c + q for c, q in zip(contexts, queries)]
    blocks_per = [-(-n // block_size) for n in lengths]
    pool = torch.randperm(sum(blocks_per) + 3)[: sum(blocks_per)] + 1
    table = torch.zeros(len(lengths), max(blocks_per), dtype=torch.int32)
    used = 0
    for r, b in enumerate(blocks_per):
        table[r, :b] = pool[used : used + b]
        used += b
    table = table.to(DEVICE)
    kv_cache, index_cache = paged_cache(int(pool.max()) + 1, block_size), paged_cache(int(pool.max()) + 1, block_size)
    rows_kv = [torch.randn(n, 512, device=DEVICE).to(torch.float16) for n in lengths]
    rows_ik = [torch.randn(n, 128, device=DEVICE).to(torch.float16) for n in lengths]
    for r, n in enumerate(lengths):
        positions = torch.arange(n, device=DEVICE)
        slots = table[r, positions // block_size].long() * block_size + positions % block_size
        write_rows(rows_kv[r], rows_ik[r], slots, kv_cache, index_cache)
    tokens = sum(queries)
    requests = torch.cat([torch.full((q,), r, dtype=torch.int32) for r, q in enumerate(queries)]).to(DEVICE)
    token_position = torch.cat([torch.arange(c, c + q) for c, q in zip(contexts, queries)]).to(DEVICE)
    slot_mapping = torch.zeros(tokens, dtype=torch.int64, device=DEVICE)
    q = torch.randn(tokens, heads, 256, device=DEVICE).to(torch.float16)
    iq = torch.randn(tokens, 4, 128, device=DEVICE)
    iw = torch.randn(tokens, 4, device=DEVICE)
    out = torch.zeros(tokens, heads, 256, device=DEVICE)
    width = max(lengths)
    scores = index_scores(iq, iw, index_cache, table, requests, token_position, slot_mapping, 0, tokens, width, topk)
    picks, counts = select_keys(scores, token_position, slot_mapping, 0, topk)
    sparse_attention(q, kv_cache, picks, counts, table, requests, out, 0, 1 / 16, splits)
    first = 0
    for r, (c, n) in enumerate(zip(contexts, lengths)):
        rows = slice(first, first + queries[r])
        keys = rows_kv[r][:, :256].float()
        values = rows_kv[r][:, 256:].float()
        expected = sparse_mqa_rows(
            q[rows], keys, values, token_position[rows], 1 / 16, topk,
            iq[rows] if n > topk else None, iw[rows] if n > topk else None,
            rows_ik[r].float() if n > topk else None,
        )
        assert relative_error(out[rows], expected) < 1e-5
        first += queries[r]


def test_write_rows_skips_padding():
    kv_cache, index_cache = paged_cache(4, 16), paged_cache(4, 16)
    kv = torch.ones(2, 512, device=DEVICE, dtype=torch.float16)
    ik = torch.ones(2, 128, device=DEVICE)
    write_rows(kv, ik, torch.tensor([5, -1], device=DEVICE), kv_cache, index_cache)
    assert kv_cache.view(-1, CACHE_ROW)[5].sum().item() == 512
    assert kv_cache.sum().item() == 512 and index_cache.sum().item() == 128


def naive_delta_product_step(q, k, v, g, beta, state):
    q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) * q.shape[-1] ** -0.5
    k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = state * g.exp()[:, None, None]
    for j in range(k.shape[1]):
        predicted = torch.einsum("hvk,hk->hv", state, k[:, j])
        state = state + beta[:, j, None, None] * torch.einsum("hv,hk->hvk", v[:, j] - predicted, k[:, j])
    return torch.einsum("hvk,hk->hv", state, q), state


def test_gdp_decode_matches_naive_householder_steps():
    torch.manual_seed(3)
    tokens, heads, updates, dk, dv = 4, 6, 3, 128, 64
    q = torch.randn(tokens, heads, dk, dtype=torch.float16)
    k = torch.randn(tokens, heads, updates, dk, dtype=torch.float16)
    v = torch.randn(tokens, heads, updates, dv, dtype=torch.float16)
    mixed = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1)
    decay = torch.randn(tokens, heads)
    beta_logits = torch.randn(tokens, heads * updates)
    a_log, dt_bias = torch.randn(heads) * 0.5, torch.randn(heads)
    pool = torch.randn(10, heads, dv, dk) * 0.1
    slots = torch.tensor([3, 0, 9, 5])
    device_pool = pool.clone().to(DEVICE)
    out = torch.full((tokens, heads, dv), 7.0, device=DEVICE)
    gdp_decode(
        mixed.to(DEVICE), decay.to(DEVICE), beta_logits.to(DEVICE), a_log.to(DEVICE), dt_bias.to(DEVICE),
        device_pool, slots.to(DEVICE), out, updates, None,
    )
    g = -a_log.exp() * F.softplus(decay + dt_bias)
    beta = beta_logits.sigmoid().view(tokens, heads, updates)
    for t in range(tokens):
        if slots[t] == 0:
            assert not out[t].any() and torch.equal(device_pool[0].cpu(), pool[0])
            continue
        expected, state = naive_delta_product_step(
            q[t].float(), k[t].float(), v[t].float(), g[t], beta[t], pool[slots[t]]
        )
        assert relative_error(out[t].cpu(), expected) < 1e-5
        assert relative_error(device_pool[slots[t]].cpu(), state) < 1e-5


def paged_request(length: int, block_size: int = 256):
    blocks = -(-length // block_size)
    table = (torch.randperm(blocks + 2)[:blocks] + 1).int().view(1, -1).to(DEVICE)
    kv_cache, index_cache = paged_cache(blocks + 3, block_size), paged_cache(blocks + 3, block_size)
    positions = torch.arange(length, device=DEVICE)
    slots = table[0, positions // block_size].long() * block_size + positions % block_size
    kv = torch.randn(length, 512, device=DEVICE).to(torch.float16)
    ik = torch.randn(length, 128, device=DEVICE).to(torch.float16)
    write_rows(kv, ik, slots, kv_cache, index_cache)
    return table, kv_cache, index_cache, kv, ik


@pytest.mark.parametrize("context,queries", [(2048, 300), (5000, 77), (9000, 1)])
def test_gemm_index_scores_match_per_row_scores(context, queries):
    torch.manual_seed(context + queries)
    topk, length = 2048, context + queries
    table, _, index_cache, _, ik = paged_request(length)
    keys = request_index_keys(index_cache, table, 0, length, 128)
    assert torch.equal(keys, ik.float())
    iq = torch.randn(queries, 4, 128, device=DEVICE)
    iw = torch.randn(queries, 4, device=DEVICE)
    token_position = torch.arange(context, length, device=DEVICE)
    requests = torch.zeros(queries, dtype=torch.int32, device=DEVICE)
    slot_mapping = torch.zeros(queries, dtype=torch.int64, device=DEVICE)
    per_row = index_scores(iq, iw, index_cache, table, requests, token_position, slot_mapping, 0, queries, length, topk)
    gemm = gemm_index_scores(iq, iw, keys)
    causal = torch.arange(length, device=DEVICE)[None, :] <= token_position[:, None]
    assert torch.allclose(per_row[causal], gemm[causal], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("context,queries", [(0, 300), (1000, 1048), (2000, 1)])
def test_causal_prefill_attention_matches_reference(context, queries):
    torch.manual_seed(context + queries + 1)
    length = context + queries
    table, kv_cache, _, kv, _ = paged_request(length)
    q = torch.randn(queries, 4, 256, device=DEVICE).to(torch.float16)
    token_position = torch.arange(context, length, device=DEVICE)
    out = torch.zeros(queries, 4, 256, device=DEVICE)
    causal_prefill_attention(q, kv_cache, table, 0, token_position, 1 / 16, out)
    expected = sparse_mqa_rows(q, kv[:, :256].float(), kv[:, 256:].float(), token_position, 1 / 16, 2048,
                               None, None, None)
    assert relative_error(out, expected) < 1e-5


def test_gemm_index_scores_do_not_depend_on_batch_rows_or_key_count():
    torch.manual_seed(7)
    keys = torch.randn(9000, 128, device=DEVICE)
    iq = torch.randn(300, 4, 128, device=DEVICE)
    iw = torch.randn(300, 4, device=DEVICE)
    whole = gemm_index_scores(iq, iw, keys)
    for lo, hi, length in [(17, 18, 9000), (100, 163, 5000), (5, 300, 2600), (250, 300, 8999)]:
        part = gemm_index_scores(iq[lo:hi], iw[lo:hi], keys[:length])
        assert torch.equal(part, whole[lo:hi, :length])


def gdp_prefill(q, k, v, g, beta, state):
    eq, ek, ev, eg, ebeta = expand_householder_updates(q, k, v, g, beta)
    out, final = chunk_gated_delta_rule(
        q=eq, k=ek, v=ev, g=eg, beta=ebeta, initial_state=state, output_final_state=True,
        cu_seqlens=torch.tensor([0, eq.shape[1]], dtype=torch.int32, device=DEVICE), use_qk_l2norm_in_kernel=True,
    )
    return last_update_rows(out, k.shape[2]), final


@pytest.mark.parametrize("split", [256, 2048, 2304])
def test_gdp_prefill_state_is_bit_identical_when_split_at_a_cache_block(split):
    torch.manual_seed(split)
    tokens, heads, updates, dk, dv = 3000, 4, 3, 128, 64
    q = torch.randn(tokens, heads, dk, device=DEVICE).half()
    k = torch.randn(tokens, heads, updates, dk, device=DEVICE).half()
    v = torch.randn(tokens, heads, updates, dv, device=DEVICE).half()
    g = -torch.rand(tokens, heads, device=DEVICE) * 0.1
    beta = torch.rand(tokens, heads, updates, device=DEVICE)
    zero = torch.zeros(1, heads, dv, dk, device=DEVICE)
    cold_out, cold_state = gdp_prefill(q, k, v, g, beta, zero)
    _, checkpoint = gdp_prefill(q[:split], k[:split], v[:split], g[:split], beta[:split], zero)
    warm_out, warm_state = gdp_prefill(q[split:], k[split:], v[split:], g[split:], beta[split:], checkpoint)
    assert torch.equal(warm_state, cold_state)
    assert torch.equal(warm_out, cold_out[split:])


@pytest.mark.parametrize("context", [300, 2047, 5000])
def test_a_decode_row_in_a_mixed_step_attends_like_a_uniform_decode_step(context):
    torch.manual_seed(context)
    topk, heads, length = 2048, 4, context + 1
    table, kv_cache, index_cache, kv, ik = paged_request(length)
    q = torch.randn(1, heads, 256, device=DEVICE).to(torch.float16)
    iq = torch.randn(1, 4, 128, device=DEVICE)
    iw = torch.randn(1, 4, device=DEVICE)
    position = torch.tensor([context], device=DEVICE)
    request = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    slot = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    uniform = torch.zeros(1, heads, 256, device=DEVICE)
    scores = index_scores(iq, iw, index_cache, table, request, position, slot, 0, 1, length, topk)
    picks, counts = select_keys(scores, position, slot, 0, topk)
    sparse_attention(q, kv_cache, picks, counts, table, request, uniform, 0, 1 / 16, 8)
    mixed = torch.zeros(1, heads, 256, device=DEVICE)
    if length <= topk:
        causal_prefill_attention(q, kv_cache, table, 0, position, 1 / 16, mixed)
    else:
        scores = gemm_index_scores(iq, iw, request_index_keys(index_cache, table, 0, length, 128))
        picks, counts = select_keys(scores, position, slot, 0, topk)
        sparse_attention(q, kv_cache, picks, counts, table, request, mixed, 0, 1 / 16, 1)
    expected = sparse_mqa_rows(
        q, kv[:, :256].float(), kv[:, 256:].float(), position, 1 / 16, topk,
        iq if length > topk else None, iw if length > topk else None, ik.float() if length > topk else None,
    )
    assert relative_error(uniform, expected) < 1e-5
    assert relative_error(mixed, expected) < 1e-5


def test_a_decode_row_in_a_mixed_step_convolves_like_a_uniform_decode_step():
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

    torch.manual_seed(6)
    dim, width, prefill = 4608, 4, 300
    weight = torch.randn(dim, width, device=DEVICE).half()
    states = torch.randn(4, dim, width - 1, device=DEVICE).half()
    x = torch.randn(1 + prefill, dim, device=DEVICE).half()
    uniform_states = states.clone()
    uniform = causal_conv1d_update(x[:1], uniform_states, weight, None, "silu",
                                   conv_state_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE))
    mixed_states = states.clone()
    mixed = causal_conv1d_fn(
        x.t(), weight, None, conv_states=mixed_states,
        query_start_loc=torch.tensor([0, 1, 1 + prefill], dtype=torch.int32, device=DEVICE),
        cache_indices=torch.tensor([2, 3], dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor([True, False], device=DEVICE), activation="silu",
    ).t()
    window = torch.cat([states[2].float(), x[0].float()[:, None]], dim=1)
    expected = F.silu((window * weight.float()).sum(dim=1))
    assert relative_error(uniform[0], expected) < 2e-3
    assert relative_error(mixed[0], expected) < 2e-3
    assert torch.equal(mixed_states[2], uniform_states[2])
