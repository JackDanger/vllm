# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""iHC pre/post Triton kernels on gfx906, with fp32 residual streams.

The kernels are upstream's ROCm `hy_v4/amd/triton_ihc.py` ones, which reduce in
fp32 and store in the output's dtype; only the wrappers differ: the streams are
fp32, the pre output (the sub-block input) is the activation dtype, and the
post output is a new fp32 stream tensor.

Every sub-block input goes straight into an RMSNorm, so `ihc_pre` can apply it in
its second stage (one program per token holds the whole row), rounding as vLLM's
rms_norm kernel does. Inside a decoder layer the attention block's `ihc_post` also
computes the MLP block's first-stage partials from the streams it has just written,
chunk by chunk as the first stage would, so that `ihc_pre` skips its first stage.
Each is one graph node fewer; on gfx906 each node also costs idle time when a FULL
graph completes.
"""

import torch

from vllm.triton_utils import tl, triton

_BLOCK_K = 1024
_BLOCK_D = 1024
_PRE_STAGE1_WARPS = 8
_PRE_STAGE2_WARPS = 4
_PRE_STAGE2_NORM_WARPS = 8
_POST_WARPS = 4


@triton.jit
def _ihc_pre_stage1(
    x_ptr,
    weight_ptr,
    partial_ptr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    k_offsets = split_idx * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offsets < K_TOTAL
    x = tl.load(x_ptr + token_idx * K_TOTAL + k_offsets, mask=k_mask, other=0.0).to(
        tl.float32
    )
    weight_offsets = hc_idx[:, None] * K_TOTAL + k_offsets[None, :]
    weight_mask = hc_mask[:, None] & k_mask[None, :]
    pre_mix = tl.sum(
        tl.load(
            weight_ptr + weight_offsets,
            mask=weight_mask,
            other=0.0,
        )
        * x[None, :],
        axis=1,
    )
    post_mix = tl.sum(
        tl.load(
            weight_ptr + HC_MULT * K_TOTAL + weight_offsets,
            mask=weight_mask,
            other=0.0,
        )
        * x[None, :],
        axis=1,
    )
    partial = partial_ptr + (token_idx * NUM_SPLITS + split_idx) * PARTIAL_STRIDE
    tl.store(partial, tl.sum(x * x, axis=0))
    tl.store(partial + 1 + hc_idx, pre_mix, mask=hc_mask)
    tl.store(partial + 1 + HC_POW2 + hc_idx, post_mix, mask=hc_mask)


@triton.jit
def _ihc_pre_stage2(
    x_ptr,
    partial_ptr,
    scale_ptr,
    base_ptr,
    output_ptr,
    post_ptr,
    norm_weight_ptr,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    OUT_NORM_EPS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hidden_block_idx = tl.program_id(1)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    partial_row = partial_ptr + token_idx * NUM_SPLITS * PARTIAL_STRIDE
    sum_squares = tl.zeros((), dtype=tl.float32)
    pre_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
    post_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
    for split_idx in tl.static_range(NUM_SPLITS):
        partial = partial_row + split_idx * PARTIAL_STRIDE
        sum_squares += tl.load(partial)
        pre_mix += tl.load(partial + 1 + hc_idx, mask=hc_mask, other=0.0)
        post_mix += tl.load(partial + 1 + HC_POW2 + hc_idx, mask=hc_mask, other=0.0)

    x_row = x_ptr + token_idx * K_TOTAL
    reciprocal_rms = tl.rsqrt(sum_squares / K_TOTAL + NORM_EPS)
    pre_scale = tl.load(scale_ptr)
    post_scale = tl.load(scale_ptr + 1)
    pre_base = tl.load(base_ptr + hc_idx, mask=hc_mask, other=0.0)
    post_base = tl.load(base_ptr + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
    pre = tl.sigmoid(pre_mix * reciprocal_rms * pre_scale + pre_base) + HC_EPS
    post = (
        MAGNITUDE * tl.sigmoid(post_mix * reciprocal_rms * post_scale + post_base)
        + HC_EPS
    )
    if hidden_block_idx == 0:
        tl.store(post_ptr + token_idx * HC_MULT + hc_idx, post, mask=hc_mask)

    hidden_offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
    hidden_mask = hidden_offsets < HIDDEN_SIZE
    output = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for channel_idx in tl.static_range(HC_MULT):
        channel = tl.load(
            x_row + channel_idx * HIDDEN_SIZE + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        gate = tl.sum(tl.where(hc_idx == channel_idx, pre, 0.0), axis=0)
        output += gate * channel
    rounded = output.to(output_ptr.dtype.element_ty)
    if APPLY_NORM:
        values = tl.where(hidden_mask, rounded.to(tl.float32), 0.0)
        reciprocal = tl.rsqrt(tl.sum(values * values, axis=0) / HIDDEN_SIZE + OUT_NORM_EPS)
        weight = tl.load(norm_weight_ptr + hidden_offsets, mask=hidden_mask, other=0.0)
        rounded = (values * reciprocal).to(output_ptr.dtype.element_ty) * weight
    tl.store(
        output_ptr + token_idx * HIDDEN_SIZE + hidden_offsets,
        rounded,
        mask=hidden_mask,
    )


@triton.jit
def _ihc_post_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    output_ptr,
    HIDDEN_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hidden_block_idx = tl.program_id(1)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    post = tl.load(post_ptr + token_idx * HC_MULT + hc_idx, mask=hc_mask, other=0.0).to(
        tl.float32
    )
    offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offsets < HIDDEN_SIZE
    x = tl.load(x_ptr + token_idx * HIDDEN_SIZE + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    residual_row = residual_ptr + token_idx * HC_MULT * HIDDEN_SIZE
    output_row = output_ptr + token_idx * HC_MULT * HIDDEN_SIZE
    for channel_idx in tl.static_range(HC_MULT):
        residual = tl.load(
            residual_row + channel_idx * HIDDEN_SIZE + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        gate = tl.sum(tl.where(hc_idx == channel_idx, post, 0.0), axis=0)
        tl.store(
            output_row + channel_idx * HIDDEN_SIZE + offsets,
            (gate * x + residual).to(output_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _ihc_post_partials_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    output_ptr,
    weight_ptr,
    partial_ptr,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hidden_block_idx = tl.program_id(1)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    post = tl.load(post_ptr + token_idx * HC_MULT + hc_idx, mask=hc_mask, other=0.0).to(
        tl.float32
    )
    offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offsets < HIDDEN_SIZE
    x = tl.load(x_ptr + token_idx * HIDDEN_SIZE + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    residual_row = residual_ptr + token_idx * HC_MULT * HIDDEN_SIZE
    output_row = output_ptr + token_idx * HC_MULT * HIDDEN_SIZE
    partial_row = partial_ptr + token_idx * NUM_SPLITS * PARTIAL_STRIDE
    for channel_idx in tl.static_range(HC_MULT):
        residual = tl.load(
            residual_row + channel_idx * HIDDEN_SIZE + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        gate = tl.sum(tl.where(hc_idx == channel_idx, post, 0.0), axis=0)
        stream = gate * x + residual
        tl.store(output_row + channel_idx * HIDDEN_SIZE + offsets, stream, mask=mask)
        k_offsets = channel_idx * HIDDEN_SIZE + offsets
        weight_offsets = hc_idx[:, None] * K_TOTAL + k_offsets[None, :]
        weight_mask = hc_mask[:, None] & mask[None, :]
        values = tl.where(mask, stream, 0.0)
        pre_mix = tl.sum(
            tl.load(weight_ptr + weight_offsets, mask=weight_mask, other=0.0) * values[None, :],
            axis=1,
        )
        post_mix = tl.sum(
            tl.load(weight_ptr + HC_MULT * K_TOTAL + weight_offsets, mask=weight_mask, other=0.0)
            * values[None, :],
            axis=1,
        )
        partial = partial_row + (channel_idx * (HIDDEN_SIZE // BLOCK_D) + hidden_block_idx) * PARTIAL_STRIDE
        tl.store(partial, tl.sum(values * values, axis=0))
        tl.store(partial + 1 + hc_idx, pre_mix, mask=hc_mask)
        tl.store(partial + 1 + HC_POW2 + hc_idx, post_mix, mask=hc_mask)


def ihc_pre(streams, weight, scale, base, magnitude, hc_eps, norm_eps, out_dtype,
            out_norm_weight=None, out_norm_eps=0.0, partial=None):
    """`[T, hc, d]` fp32 streams -> (`[T, d]` out_dtype input, `[T, hc]` fp32 post gates).

    With `out_norm_weight`, the input comes back RMS-normalized with that weight and epsilon.
    With `partial` (from `ihc_post` given this pre's weight), the first stage is skipped."""
    num_tokens, hc_mult, hidden_size = streams.shape
    k_total = hc_mult * hidden_size
    hc_pow2 = triton.next_power_of_2(hc_mult)
    streams = streams.contiguous()
    output = torch.empty((num_tokens, hidden_size), dtype=out_dtype, device=streams.device)
    post = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=streams.device)
    if num_tokens == 0:
        return output, post
    num_splits = triton.cdiv(k_total, _BLOCK_K)
    partial_stride = 1 + 2 * hc_pow2
    if partial is None:
        partial = torch.empty(
            (num_tokens, num_splits, partial_stride), dtype=torch.float32, device=streams.device
        )
        _ihc_pre_stage1[(num_tokens, num_splits)](
            streams, weight, partial,
            K_TOTAL=k_total, HC_MULT=hc_mult, HC_POW2=hc_pow2, NUM_SPLITS=num_splits,
            BLOCK_K=_BLOCK_K, PARTIAL_STRIDE=partial_stride, num_warps=_PRE_STAGE1_WARPS,
            enable_fp_fusion=False,
        )
    apply_norm = out_norm_weight is not None
    block_d = triton.next_power_of_2(hidden_size) if apply_norm else _BLOCK_D
    _ihc_pre_stage2[(num_tokens, triton.cdiv(hidden_size, block_d))](
        streams, partial, scale, base, output, post,
        out_norm_weight if apply_norm else output,
        HIDDEN_SIZE=hidden_size, K_TOTAL=k_total, HC_MULT=hc_mult, HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride, BLOCK_D=block_d,
        MAGNITUDE=magnitude, NORM_EPS=norm_eps, HC_EPS=hc_eps,
        APPLY_NORM=apply_norm, OUT_NORM_EPS=out_norm_eps,
        num_warps=_PRE_STAGE2_NORM_WARPS if apply_norm else _PRE_STAGE2_WARPS, enable_fp_fusion=False,
    )
    return output, post


def post_partials_apply(streams: torch.Tensor) -> bool:
    """Whether `ihc_post` can hand the next pre its first-stage partials: each hidden block must be
    exactly one of the first stage's K chunks."""
    return _BLOCK_D == _BLOCK_K and streams.shape[-1] % _BLOCK_D == 0


def ihc_post(x, streams, post, next_weight=None):
    """post * x + streams, as new `[T, hc, d]` fp32 streams.

    With `next_weight` (the following pre's hc_fn weight), returns (streams, first-stage partials)
    for that pre instead; requires `post_partials_apply`."""
    num_tokens, hc_mult, hidden_size = streams.shape
    x, streams = x.contiguous(), streams.contiguous()
    output = torch.empty_like(streams)
    if next_weight is not None:
        hc_pow2 = triton.next_power_of_2(hc_mult)
        k_total = hc_mult * hidden_size
        num_splits = triton.cdiv(k_total, _BLOCK_K)
        partial_stride = 1 + 2 * hc_pow2
        partial = torch.empty(
            (num_tokens, num_splits, partial_stride), dtype=torch.float32, device=streams.device
        )
        if num_tokens:
            _ihc_post_partials_kernel[(num_tokens, triton.cdiv(hidden_size, _BLOCK_D))](
                x, streams, post, output, next_weight, partial,
                HIDDEN_SIZE=hidden_size, K_TOTAL=k_total, HC_MULT=hc_mult, HC_POW2=hc_pow2,
                NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride, BLOCK_D=_BLOCK_D,
                num_warps=_PRE_STAGE1_WARPS, enable_fp_fusion=False,
            )
        return output, partial
    if num_tokens == 0:
        return output
    _ihc_post_kernel[(num_tokens, triton.cdiv(hidden_size, _BLOCK_D))](
        x, streams, post, output,
        HIDDEN_SIZE=hidden_size, HC_MULT=hc_mult, HC_POW2=triton.next_power_of_2(hc_mult),
        BLOCK_D=_BLOCK_D, num_warps=_POST_WARPS, enable_fp_fusion=False,
    )
    return output
