# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl, triton

GROUP = 32
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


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


@triton.jit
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
