# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.nn.functional as F

from vllm.models.mistral_large5.gfx906.gdp import (
    expand_householder_updates,
    last_update_rows,
)
from vllm.models.mistral_large5.gfx906.model import mxfp8_grid
from vllm.models.mistral_large5.gfx906.mxfp4_moe import (
    clamped_relu2,
    dequantize_mxfp4,
    mxfp4_latent_experts,
)
from vllm.models.mistral_large5.gfx906.sparse_mqa import sparse_mqa_rows
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)

DEVICE = "cuda"


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def test_e2m1_codes_and_nibble_order():
    packed = torch.tensor([[0x21, 0xF7, 0x9A, 0x00] + [0] * 12], dtype=torch.uint8)
    scales = torch.tensor([[128]], dtype=torch.uint8)
    values = dequantize_mxfp4(packed, scales)[0, :8]
    expected = torch.tensor([0.5, 1.0, 6.0, -6.0, -1.0, -0.5, 0.0, 0.0]) * 2
    assert torch.equal(values, expected)


@pytest.mark.parametrize("tokens", [1, 7, 300])
def test_mxfp4_latent_experts_matches_dequantized_reference(tokens):
    torch.manual_seed(tokens)
    experts, latent, intermediate, top_k, clamp = 64, 768, 1024, 10, 16.0
    w1 = torch.randint(0, 256, (experts, intermediate, latent // 2), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (experts, latent, intermediate // 2), dtype=torch.uint8)
    w1_scale = torch.randint(118, 124, (experts, intermediate, latent // 32), dtype=torch.uint8)
    w2_scale = torch.randint(110, 122, (experts, latent, intermediate // 32), dtype=torch.uint8)
    x = torch.randn(tokens, latent)
    topk_ids = torch.stack([torch.randperm(experts)[:top_k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, top_k)

    dense_w1 = dequantize_mxfp4(w1, w1_scale)
    dense_w2 = dequantize_mxfp4(w2, w2_scale)
    expected = torch.zeros(tokens, latent)
    for t in range(tokens):
        for slot in range(top_k):
            e = topk_ids[t, slot]
            hidden = clamped_relu2(x[t] @ dense_w1[e].T, clamp)
            expected[t] += weights[t, slot] * (hidden @ dense_w2[e].T)

    actual = mxfp4_latent_experts(
        x.to(DEVICE),
        topk_ids.to(DEVICE),
        weights.to(DEVICE),
        w1.to(DEVICE),
        w1_scale.to(DEVICE),
        w2.to(DEVICE),
        w2_scale.to(DEVICE),
        clamp,
    )
    assert relative_error(actual.cpu(), expected) < 2e-3


def naive_delta_product(q, k, v, g, beta, state):
    scale = q.shape[-1] ** -0.5
    q = q.float() / torch.sqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
    k = k.float() / torch.sqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
    state = state.clone().float()
    outputs = []
    for t in range(q.shape[0]):
        state = state * g[t].exp()[:, None, None]
        for j in range(k.shape[2]):
            kj, vj, bj = k[t, :, j], v[t, :, j].float(), beta[t, :, j]
            predicted = torch.einsum("hvk,hk->hv", state, kj)
            state = state + bj[:, None, None] * torch.einsum(
                "hv,hk->hvk", vj - predicted, kj
            )
        outputs.append(torch.einsum("hvk,hk->hv", state, q[t] * scale))
    return torch.stack(outputs), state


def gdp_inputs(tokens, heads=6, updates=3, dk=128, dv=64, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(tokens, heads, dk, dtype=torch.float16)
    k = torch.randn(tokens, heads, updates, dk, dtype=torch.float16)
    v = torch.randn(tokens, heads, updates, dv, dtype=torch.float16)
    g = -torch.rand(tokens, heads) * 0.3
    beta = torch.rand(tokens, heads, updates)
    return q, k, v, g, beta


def test_householder_layout_is_head_major():
    q, k, v, g, beta = gdp_inputs(2)
    eq, ek, ev, eg, ebeta = expand_householder_updates(q, k, v, g, beta)
    assert torch.equal(ek[0, 4], k[1, :, 1])
    assert torch.equal(ev[0, 5], v[1, :, 2])
    assert torch.equal(ebeta[0, 3], beta[1, :, 0])
    assert torch.equal(eg[0, 3], g[1]) and not eg[0, 4].any()
    assert torch.equal(eq[0, 5], q[1]) and not eq[0, 3].any()


@pytest.mark.parametrize("lengths", [[1], [70], [5, 130, 33]])
def test_chunked_gdp_matches_naive_recurrence(lengths):
    total = sum(lengths)
    q, k, v, g, beta = gdp_inputs(total, seed=total)
    initial = torch.randn(len(lengths), 6, 64, 128) * 0.1
    cu = torch.tensor([0] + lengths).cumsum(0)
    eq, ek, ev, eg, ebeta = (
        t.to(DEVICE) for t in expand_householder_updates(q, k, v, g, beta)
    )
    out, final = chunk_gated_delta_rule(
        q=eq, k=ek, v=ev, g=eg, beta=ebeta,
        initial_state=initial.to(DEVICE),
        output_final_state=True,
        cu_seqlens=(cu * 3).to(DEVICE),
        use_qk_l2norm_in_kernel=True,
    )
    out = last_update_rows(out, 3).cpu()
    for i in range(len(lengths)):
        lo, hi = cu[i].item(), cu[i + 1].item()
        expected, expected_state = naive_delta_product(
            q[lo:hi], k[lo:hi], v[lo:hi], g[lo:hi], beta[lo:hi], initial[i]
        )
        assert relative_error(out[lo:hi], expected) < 2e-3
        assert relative_error(final[i].cpu(), expected_state) < 2e-3


def test_recurrent_gdp_decode_matches_naive_step():
    batch = 4
    q, k, v, g, beta = gdp_inputs(batch, seed=7)
    pool = torch.randn(10, 6, 64, 128) * 0.1
    slots = torch.tensor([3, 1, 9, 5])
    eq, ek, ev, eg, ebeta = (
        t.to(DEVICE) for t in expand_householder_updates(q, k, v, g, beta)
    )
    device_pool = pool.clone().to(DEVICE)
    out, _ = fused_recurrent_gated_delta_rule(
        q=eq, k=ek, v=ev, g=eg, beta=ebeta,
        initial_state=device_pool,
        inplace_final_state=True,
        cu_seqlens=(torch.arange(batch + 1) * 3).to(DEVICE),
        ssm_state_indices=slots.view(batch, 1).repeat_interleave(3, dim=1).to(DEVICE),
        use_qk_l2norm_in_kernel=True,
    )
    out = last_update_rows(out, 3).cpu()
    for b in range(batch):
        expected, state = naive_delta_product(
            q[b : b + 1], k[b : b + 1], v[b : b + 1], g[b : b + 1], beta[b : b + 1],
            pool[slots[b]],
        )
        assert relative_error(out[b : b + 1], expected) < 2e-3
        assert relative_error(device_pool[slots[b]].cpu(), state) < 2e-3


def dense_sparse_mqa(q, keys, values, positions, scale, topk, iq, iw, ik):
    out = torch.empty(q.shape[0], q.shape[1], values.shape[1])
    for row, p in enumerate(positions.tolist()):
        visible = torch.arange(p + 1)
        if iq is not None and p + 1 > topk:
            score = (torch.relu(iq[row] @ ik[: p + 1].T) * iw[row][:, None]).sum(0)
            visible = score.topk(topk).indices
        logits = (q[row].float() @ keys[visible].T) * scale
        out[row] = logits.softmax(-1) @ values[visible]
    return out


@pytest.mark.parametrize("context,queries", [(0, 40), (3000, 1), (2030, 50)])
def test_sparse_mqa_rows_matches_dense_reference(context, queries):
    torch.manual_seed(context + queries)
    topk, length = 2048, context + queries
    q = torch.randn(queries, 4, 256, dtype=torch.float16)
    keys, values = torch.randn(length, 256), torch.randn(length, 256)
    iq, ik, iw = torch.randn(queries, 4, 128).abs(), torch.randn(length, 128).abs(), torch.rand(queries, 4) + 0.1
    positions = torch.arange(context, length)
    index = (iq, iw, ik) if length > topk else (None, None, None)
    actual = sparse_mqa_rows(
        q.to(DEVICE), keys.to(DEVICE), values.to(DEVICE), positions.to(DEVICE),
        1 / 16, topk, *(t.to(DEVICE) if t is not None else None for t in index),
    )
    expected = dense_sparse_mqa(q, keys, values, positions, 1 / 16, topk, *index)
    assert relative_error(actual.cpu(), expected) < 1e-4


def test_sparse_mqa_never_reads_future_keys():
    torch.manual_seed(1)
    queries, length = 3000, 3000
    q = torch.randn(queries, 1, 256, dtype=torch.float16, device=DEVICE)
    keys = torch.randn(length, 256, device=DEVICE)
    values = torch.randn(length, 256, device=DEVICE)
    iq = torch.randn(queries, 4, 128, device=DEVICE)
    ik = torch.randn(length, 128, device=DEVICE)
    iw = torch.randn(queries, 4, device=DEVICE)
    positions = torch.arange(length, device=DEVICE)
    rows = slice(0, 300)
    base = sparse_mqa_rows(q[rows], keys, values, positions[rows], 1 / 16, 2048, iq[rows], iw[rows], ik)
    keys[400:] = torch.randn_like(keys[400:]) * 100
    values[400:] = torch.randn_like(values[400:]) * 100
    ik[400:] = torch.randn_like(ik[400:]) * 100
    moved = sparse_mqa_rows(q[rows], keys, values, positions[rows], 1 / 16, 2048, iq[rows], iw[rows], ik)
    assert (base - moved).abs().max().item() < 1e-5


def test_mxfp8_grid_is_idempotent_and_close():
    torch.manual_seed(0)
    weight = torch.randn(64, 256, dtype=torch.bfloat16) * 0.02
    scale = weight.float().abs().view(64, 8, 32).amax(-1) / 448
    once = mxfp8_grid(weight, scale)
    assert torch.equal(mxfp8_grid(once, scale), once)
    assert relative_error(once, weight) < 0.05
    assert F.cosine_similarity(once.flatten(), weight.float().flatten(), dim=0) > 0.998
