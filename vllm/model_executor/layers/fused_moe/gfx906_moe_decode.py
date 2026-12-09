"""Decode-sized MoE expert GEMVs (int4 and fp16 weights) for gfx906.

The generic `fused_moe_kernel_gptq_awq` pads each expert to a 16-row tile and runs `tl.dot`, which
gfx906 emulates without matrix cores; at decode (1-64 tokens x top-k) a layer takes 2.4-4.6x as
long as this kernel, which gives every (token, expert) pair its own programs, streams each packed
row once and applies scale and zero point per group. Each weight byte becomes an fp16 pair
(1024 + nibble, via the exponent bits) that `v_dot2_f32_f16` multiplies with an activation pair, and
the 1024 offset folds into the zero-point correction. The fp16 variant serves unquantized experts
(the MTP layer's), which the generic `fused_moe_kernel` runs the same padded way. The down GEMV
applies the SwiGLU to the gate-up output as it loads it, the way the separate kernel computes it
(silu rounded to fp16, then an fp16 product; about 2 in 10^4 activations come out one ulp apart
through `exp`), so a layer's experts take one launch fewer.
"""

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_PAIRS = 640


@triton.jit
def _dot2(a, b, c):
    return tl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=tl.float32, is_pure=True, pack=1)
MAX_FP16_PAIRS = 160


@triton.jit
def _fp16_halves(pairs):
    low = (pairs & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    high = ((pairs >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    return low, high


@triton.jit
def _swiglu(gate, up, LIMIT: tl.constexpr, CLAMP: tl.constexpr):
    if CLAMP:
        gate = tl.minimum(gate, LIMIT)
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    activation = (gate * tl.sigmoid(gate)).to(tl.float16) * up.to(tl.float16)
    return activation.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF


@triton.jit
def _swiglu_pairs(gate_pairs, up_pairs, LIMIT: tl.constexpr, CLAMP: tl.constexpr):
    gate_low, gate_high = _fp16_halves(gate_pairs)
    up_low, up_high = _fp16_halves(up_pairs)
    return _swiglu(gate_low, up_low, LIMIT, CLAMP) | (_swiglu(gate_high, up_high, LIMIT, CLAMP) << 16)


@triton.jit
def _moe_int4_gemv_kernel(
    x_ptr, w_ptr, s_ptr, z_ptr, ids_ptr, tw_ptr, y_ptr,
    N, K,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_sk,
    stride_ze, stride_zn, stride_zk, stride_ym,
    TOP_K: tl.constexpr, GROUP: tl.constexpr, HAS_ZP: tl.constexpr, MUL_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SWIGLU: tl.constexpr = False, LIMIT: tl.constexpr = 0.0, CLAMP: tl.constexpr = False,
):
    pair = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(ids_ptr + pair).to(tl.int64)
    row = pair // TOP_K
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    if expert < 0:
        tl.store(y_ptr + pair * stride_ym + n, tl.zeros((BLOCK_N,), dtype=y_ptr.dtype.element_ty), mask=n_mask)
        return
    GROUPS: tl.constexpr = BLOCK_K // GROUP
    HALF: tl.constexpr = GROUP // 2
    byte = tl.arange(0, BLOCK_K // 2)
    grp = tl.arange(0, GROUPS)
    x_pairs = (x_ptr + row * stride_xm).to(tl.pointer_type(tl.int32))
    w_row = w_ptr + expert * stride_we + n.to(tl.int64)[:, None] * stride_wn
    ones = tl.full((BLOCK_K // 2,), 0x3C003C00, dtype=tl.int32)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kb = k0 // 2 + byte
        kb_mask = kb < K // 2
        b = tl.load(w_row + kb[None, :], mask=n_mask[:, None] & kb_mask[None, :], other=0).to(tl.int32)
        q = ((b & 0xF) | 0x6400) | ((((b >> 4) & 0xF) | 0x6400) << 16)
        if SWIGLU:
            xp = _swiglu_pairs(tl.load(x_pairs + kb, mask=kb_mask, other=0),
                               tl.load(x_pairs + K // 2 + kb, mask=kb_mask, other=0), LIMIT, CLAMP)
        else:
            xp = tl.load(x_pairs + kb, mask=kb_mask, other=0)
        d = _dot2(q, tl.broadcast_to(xp[None, :], (BLOCK_N, BLOCK_K // 2)),
                  tl.zeros((BLOCK_N, BLOCK_K // 2), dtype=tl.float32))
        dot = tl.sum(tl.reshape(d, (BLOCK_N, GROUPS, HALF)), axis=2)
        xsum = tl.sum(tl.reshape(_dot2(xp, ones, tl.zeros((BLOCK_K // 2,), dtype=tl.float32)), (GROUPS, HALF)),
                      axis=1)
        g = k0 // GROUP + grp
        g_mask = n_mask[:, None] & (g < K // GROUP)[None, :]
        scale = tl.load(s_ptr + expert * stride_se + n[:, None] * stride_sn + g[None, :] * stride_sk,
                        mask=g_mask, other=0.0).to(tl.float32)
        if HAS_ZP:
            zb = tl.load(z_ptr + expert * stride_ze + (n // 2)[:, None] * stride_zn + g[None, :] * stride_zk,
                         mask=g_mask, other=0).to(tl.int32)
            zero = ((zb >> ((n % 2) * 4)[:, None]) & 0xF).to(tl.float32) + 1024.0
        else:
            zero = 1032.0
        acc += tl.sum(scale * (dot - zero * xsum[None, :]), axis=1)
    if MUL_WEIGHT:
        acc *= tl.load(tw_ptr + pair).to(tl.float32)
    tl.store(y_ptr + pair * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


def decode_experts_fp16_apply(num_pairs: int) -> bool:
    return num_pairs <= MAX_FP16_PAIRS


def swiglu(out: torch.Tensor, gate_up: torch.Tensor, clamp_limit: float | None) -> None:
    """silu(gate) * up, with HYV4's clamp(gate, max) / clamp(up, +-limit) when set."""
    if clamp_limit is None:
        torch.ops._C.silu_and_mul(out, gate_up)
    else:
        torch.ops._C.silu_and_mul_with_clamp(out, gate_up, clamp_limit, 1.0, 0.0)


def decode_experts_apply(num_pairs: int, group_size: int, k: int, n: int) -> bool:
    return (num_pairs <= MAX_PAIRS and group_size in (32, 64, 128)
            and k % group_size == 0 and n % group_size == 0)


def _launch(x, w, scale, zero, topk_ids, topk_weights, top_k, group_size, out, swiglu=False,
            clamp_limit=None):
    """With `swiglu`, `x` holds each pair's [gate | up] and the GEMV multiplies silu(gate) * up."""
    pairs = topk_ids.numel()
    n, k = w.size(1), x.size(1) // 2 if swiglu else x.size(1)
    if k >= 1024:
        block_n, block_k = (16, 512) if pairs <= 16 else (16, 128)
    else:
        block_n, block_k = (16, 128) if pairs <= 20 else (32, 128) if pairs <= 160 else (64, 128)
    block_k = max(block_k, group_size)
    z = zero if zero is not None else scale
    tw = topk_weights if topk_weights is not None else scale
    _moe_int4_gemv_kernel[(pairs, triton.cdiv(n, block_n))](
        x, w, scale, z, topk_ids, tw, out, n, k,
        x.stride(0), w.stride(0), w.stride(1), scale.stride(0), scale.stride(1), scale.stride(2),
        z.stride(0), z.stride(1), z.stride(2), out.stride(0),
        TOP_K=top_k, GROUP=group_size, HAS_ZP=zero is not None,
        MUL_WEIGHT=topk_weights is not None, BLOCK_N=block_n, BLOCK_K=block_k,
        SWIGLU=swiglu, LIMIT=float(clamp_limit or 0.0), CLAMP=clamp_limit is not None, num_warps=1,
    )


def decode_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool,
    group_size: int,
    out: torch.Tensor | None = None,
    clamp_limit: float | None = None,
) -> torch.Tensor:
    logger.info_once("gfx906 fast path: int4 MoE GEMV for up to %d token-expert pairs", MAX_PAIRS)
    m, hidden = hidden_states.shape
    top_k = topk_ids.size(1)
    gate_up = w1.size(1)
    ids = topk_ids.reshape(-1).contiguous()
    weights = topk_weights.reshape(-1).contiguous()
    cache1 = torch.empty(m * top_k, gate_up, dtype=hidden_states.dtype, device=hidden_states.device)
    _launch(hidden_states, w1, w1_scale, w1_zp, ids,
            weights if apply_router_weight_on_input else None, top_k, group_size, cache1)
    cache3 = torch.empty(m, top_k, hidden, dtype=hidden_states.dtype, device=hidden_states.device)
    _launch(cache1, w2, w2_scale, w2_zp, ids,
            None if apply_router_weight_on_input else weights, 1, group_size, cache3.view(m * top_k, hidden),
            swiglu=True, clamp_limit=clamp_limit)
    if out is None:
        out = torch.empty_like(hidden_states)
    ops.moe_sum(cache3, out)
    return out


@triton.jit
def _moe_fp16_gemv_kernel(
    x_ptr, w_ptr, ids_ptr, tw_ptr, y_ptr, N, K, stride_xm, stride_we, stride_wn, stride_ym,
    TOP_K: tl.constexpr, MUL_WEIGHT: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pair = tl.program_id(0)
    expert = tl.load(ids_ptr + pair).to(tl.int64)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    if expert < 0:
        tl.store(y_ptr + pair * stride_ym + n, tl.zeros((BLOCK_N,), dtype=y_ptr.dtype.element_ty), mask=n_mask)
        return
    row = pair // TOP_K
    w_row = w_ptr + expert * stride_we + n.to(tl.int64)[:, None] * stride_wn
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < K
        w = tl.load(w_row + k[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_xm + k, mask=k_mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    if MUL_WEIGHT:
        acc *= tl.load(tw_ptr + pair).to(tl.float32)
    tl.store(y_ptr + pair * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


def _launch_fp16(x, w, topk_ids, topk_weights, top_k, out):
    pairs = topk_ids.numel()
    n, k = w.size(1), x.size(1)
    block_n, block_k = (8, 512) if k >= 1024 else (32, triton.next_power_of_2(k))
    tw = topk_weights if topk_weights is not None else x
    _moe_fp16_gemv_kernel[(pairs, triton.cdiv(n, block_n))](
        x, w, topk_ids, tw, out, n, k, x.stride(0), w.stride(0), w.stride(1), out.stride(0),
        TOP_K=top_k, MUL_WEIGHT=topk_weights is not None, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=1,
    )


def decode_experts_fp16(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    logger.info_once("gfx906 fast path: fp16 MoE GEMV for up to %d token-expert pairs", MAX_FP16_PAIRS)
    m, hidden = hidden_states.shape
    top_k = topk_ids.size(1)
    gate_up = w1.size(1)
    ids = topk_ids.reshape(-1).contiguous()
    weights = topk_weights.reshape(-1).contiguous()
    cache1 = torch.empty(m * top_k, gate_up, dtype=hidden_states.dtype, device=hidden_states.device)
    _launch_fp16(hidden_states, w1, ids, None, top_k, cache1)
    cache2 = torch.empty(m * top_k, gate_up // 2, dtype=hidden_states.dtype, device=hidden_states.device)
    torch.ops._C.silu_and_mul(cache2, cache1)
    cache3 = torch.empty(m, top_k, hidden, dtype=hidden_states.dtype, device=hidden_states.device)
    _launch_fp16(cache2, w2, ids, weights, 1, cache3.view(m * top_k, hidden))
    if out is None:
        out = torch.empty_like(hidden_states)
    ops.moe_sum(cache3, out)
    return out
