# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.mistral_large5.gfx906.invariant import ordered_sum
from vllm.triton_utils import tl, triton

GROUP = 32
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MAX_DECODE_PAIRS = 160
DECODE_BLOCK_N = 16
DECODE_BLOCK_K = 256
E2M1_AS_FP16_EXPONENT_SHIFT = 14.0


def e2m1_table(device: torch.device | str = "cpu") -> torch.Tensor:
    magnitudes = torch.tensor(E2M1, dtype=torch.float32, device=device)
    return torch.cat([magnitudes, -magnitudes])


def dequantize_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    low = (packed & 0x0F).long()
    high = (packed >> 4).long()
    codes = torch.stack((low, high), dim=-1).flatten(-2)
    values = e2m1_table(packed.device)[codes]
    exponents = scales.to(torch.int32) - 127
    group_scale = torch.exp2(exponents.to(torch.float32))
    grouped = values.unflatten(-1, (-1, GROUP)) * group_scale.unsqueeze(-1)
    return grouped.flatten(-2)


@triton.jit
def _e2m1_to_f32(code):
    magnitude_bits = code & 0x7
    exponent = magnitude_bits >> 1
    mantissa = (magnitude_bits & 0x1).to(tl.float32)
    normal = (1.0 + 0.5 * mantissa) * tl.exp2((exponent - 1).to(tl.float32))
    magnitude = tl.where(exponent == 0, 0.5 * mantissa, normal)
    return tl.where((code & 0x8) != 0, -magnitude, magnitude)


@triton.jit(do_not_specialize=['EM', 'num_valid_tokens'])
def _mxfp4_moe_kernel(
    a_ptr,
    b_ptr,
    scale_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_bn,
    stride_se,
    stride_sn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    TOP_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= num_tokens_post_padded:
        return
    offs_sorted = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_sorted).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = offs_n < N
    offs_g = tl.arange(0, GROUP_SIZE)
    shift = (offs_g % 2) * 4
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if expert >= 0:
        a_rows = a_ptr + (offs_token // TOP_K) * stride_am
        b_rows = b_ptr + expert * stride_be + offs_n * stride_bn
        s_rows = scale_ptr + expert * stride_se + offs_n * stride_sn
        for group in range(0, K // GROUP_SIZE):
            a = tl.load(
                a_rows[:, None] + group * GROUP_SIZE + offs_g[None, :],
                mask=token_mask[:, None],
                other=0.0,
            ).to(tl.float16)
            packed = tl.load(
                b_rows[None, :] + group * (GROUP_SIZE // 2) + (offs_g // 2)[:, None],
                mask=n_mask[None, :],
                other=0,
            )
            codes = (packed.to(tl.int32) >> shift[:, None]) & 0xF
            b = _e2m1_to_f32(codes).to(tl.float16)
            exponent = tl.load(s_rows + group, mask=n_mask, other=127).to(tl.int32)
            scale = tl.exp2((exponent - 127).to(tl.float32))
            partial = tl.dot(a, b, out_dtype=tl.float32)
            accumulator += partial * scale[None, :]
    if MUL_ROUTED_WEIGHT:
        routed = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * routed[:, None].to(tl.float32)
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :]
    tl.store(
        c_ptrs,
        accumulator.to(c_ptr.dtype.element_ty),
        mask=token_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _dot2(a, b, c):
    return tl.inline_asm_elementwise(
        "v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _e2m1_byte_as_fp16_pair(byte):
    return ((byte & 0x7) << 9) | ((byte & 0x8) << 12) | ((byte & 0x70) << 21) | ((byte & 0x80) << 24)


@triton.jit
def _clamped_relu2_fp16(x, CLAMP: tl.constexpr):
    clamped = CLAMP * (2.0 * tl.sigmoid(2.0 * x / CLAMP) - 1.0)
    return tl.maximum(clamped, 0.0) * tl.maximum(clamped, 0.0)


@triton.jit
def _activated_pairs(pairs, CLAMP: tl.constexpr):
    low = (pairs & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    high = ((pairs >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    low = _clamped_relu2_fp16(low, CLAMP).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    high = _clamped_relu2_fp16(high, CLAMP).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    return low | (high << 16)


@triton.jit
def _mxfp4_gemv_kernel(
    x_ptr, w_ptr, s_ptr, ids_ptr, order_ptr, tw_ptr, y_ptr, N, K,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_ym,
    TOP_K: tl.constexpr, MUL_WEIGHT: tl.constexpr, ACTIVATE: tl.constexpr, CLAMP: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE: tl.constexpr, SHIFT: tl.constexpr,
    BY_EXPERT: tl.constexpr,
):
    pair = tl.program_id(0)
    if BY_EXPERT:
        pair = tl.load(order_ptr + pair)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    expert = tl.load(ids_ptr + pair).to(tl.int64)
    row = pair // TOP_K
    GROUPS: tl.constexpr = BLOCK_K // GROUP_SIZE
    HALF: tl.constexpr = GROUP_SIZE // 2
    byte = tl.arange(0, BLOCK_K // 2)
    groups = tl.arange(0, GROUPS)
    x_pairs = (x_ptr + row * stride_xm).to(tl.pointer_type(tl.int32))
    w_rows = w_ptr + expert * stride_we + n.to(tl.int64)[:, None] * stride_wn
    s_rows = s_ptr + expert * stride_se + n.to(tl.int64)[:, None] * stride_sn
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kb = k0 // 2 + byte
        packed = tl.load(w_rows + kb[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
        xp = tl.load(x_pairs + kb)
        if ACTIVATE:
            xp = _activated_pairs(xp, CLAMP)
        d = _dot2(
            _e2m1_byte_as_fp16_pair(packed),
            tl.broadcast_to(xp[None, :], (BLOCK_N, BLOCK_K // 2)),
            tl.zeros((BLOCK_N, BLOCK_K // 2), dtype=tl.float32),
        )
        dot = tl.sum(tl.reshape(d, (BLOCK_N, GROUPS, HALF)), axis=2)
        exponent = tl.load(s_rows + (k0 // GROUP_SIZE + groups)[None, :], mask=n_mask[:, None], other=127)
        scale = tl.exp2((exponent.to(tl.int32) - 127).to(tl.float32)) * SHIFT
        acc += tl.sum(dot * scale, axis=1)
    if MUL_WEIGHT:
        acc *= tl.load(tw_ptr + pair).to(tl.float32)
    tl.store(y_ptr + pair * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


def _mxfp4_gemv(x, weight, scales, ids, out, top_k, topk_weights=None, clamp=None):
    pairs = ids.numel()
    n, k = weight.shape[1], weight.shape[2] * 2
    if k % DECODE_BLOCK_K or x.shape[1] != k or x.stride(1) != 1 or scales.stride(2) != 1:
        raise ValueError(f"mxfp4 GEMV shapes: x {tuple(x.shape)}, weight {tuple(weight.shape)}")
    by_expert = pairs > MAX_DECODE_PAIRS
    order = torch.argsort(ids, stable=True).to(torch.int32) if by_expert else ids
    _mxfp4_gemv_kernel[(pairs, triton.cdiv(n, DECODE_BLOCK_N))](
        x, weight, scales, ids, order, topk_weights if topk_weights is not None else x, out, n, k,
        x.stride(0), weight.stride(0), weight.stride(1), scales.stride(0), scales.stride(1), out.stride(0),
        TOP_K=top_k, MUL_WEIGHT=topk_weights is not None, ACTIVATE=clamp is not None,
        CLAMP=float(clamp or 1.0), BLOCK_N=DECODE_BLOCK_N, BLOCK_K=DECODE_BLOCK_K, GROUP_SIZE=GROUP,
        SHIFT=2.0**E2M1_AS_FP16_EXPONENT_SHIFT, BY_EXPERT=by_expert, num_warps=1,
    )


def mxfp4_latent_experts_decode(x, topk_ids, topk_weights, w1, w1_scales, w2, w2_scales, clamp):
    tokens, top_k = topk_ids.shape
    ids = topk_ids.reshape(-1).contiguous()
    hidden = torch.empty((ids.numel(), w1.shape[1]), dtype=torch.float16, device=x.device)
    _mxfp4_gemv(x.to(torch.float16).contiguous(), w1, w1_scales, ids, hidden, top_k)
    out = torch.empty((ids.numel(), w2.shape[1]), dtype=torch.float32, device=x.device)
    _mxfp4_gemv(
        hidden, w2, w2_scales, ids, out, 1,
        topk_weights=topk_weights.reshape(-1).to(torch.float32).contiguous(), clamp=clamp,
    )
    return ordered_sum(out.view(tokens, top_k, -1))


def mxfp4_expert_matmul(
    a: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    num_valid: int,
    block_m: int,
    topk_weights: torch.Tensor | None = None,
    block_n: int = 64,
) -> None:
    num_experts, n, packed_k = weight.shape
    k = packed_k * 2
    if a.shape[-1] != k or k % GROUP or scales.shape != (num_experts, n, k // GROUP):
        raise ValueError(
            f"mxfp4 shapes: a {tuple(a.shape)}, weight {tuple(weight.shape)}, "
            f"scales {tuple(scales.shape)}"
        )
    if a.stride(-1) != 1 or weight.stride(-1) != 1 or scales.stride(-1) != 1:
        raise ValueError("mxfp4_expert_matmul needs unit inner strides")
    em = sorted_token_ids.shape[0]
    grid = (triton.cdiv(em, block_m), triton.cdiv(n, block_n))
    _mxfp4_moe_kernel[grid](
        a,
        weight,
        scales,
        out,
        topk_weights if topk_weights is not None else a,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n,
        k,
        em,
        num_valid,
        a.stride(0),
        weight.stride(0),
        weight.stride(1),
        scales.stride(0),
        scales.stride(1),
        out.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        GROUP_SIZE=GROUP,
        MUL_ROUTED_WEIGHT=topk_weights is not None,
        TOP_K=top_k,
        num_warps=4,
    )


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    clamped = clamp * torch.tanh(x.float() / clamp)
    return torch.relu(clamped).square().to(x.dtype)


def mxfp4_latent_experts(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    clamp: float,
    block_m: int = 16,
) -> torch.Tensor:
    tokens, top_k = topk_ids.shape
    if topk_ids.numel() <= MAX_DECODE_PAIRS:
        return mxfp4_latent_experts_decode(x, topk_ids, topk_weights, w1, w1_scales, w2, w2_scales, clamp)
    num_experts, intermediate, _ = w1.shape
    latent = w2.shape[1]
    sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
        topk_ids, block_m, num_experts
    )
    hidden = torch.empty(
        (tokens * top_k, intermediate), dtype=torch.float16, device=x.device
    )
    mxfp4_expert_matmul(
        x.to(torch.float16).contiguous(),
        w1,
        w1_scales,
        hidden,
        sorted_ids,
        expert_ids,
        num_post_padded,
        top_k,
        topk_ids.numel(),
        block_m,
    )
    hidden = clamped_relu2(hidden, clamp)
    out = torch.empty((tokens * top_k, latent), dtype=torch.float32, device=x.device)
    mxfp4_expert_matmul(
        hidden,
        w2,
        w2_scales,
        out,
        sorted_ids,
        expert_ids,
        num_post_padded,
        1,
        topk_ids.numel(),
        block_m,
        topk_weights=topk_weights.reshape(-1).to(torch.float32).contiguous(),
    )
    return out.view(tokens, top_k, latent).sum(dim=1)
