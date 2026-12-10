"""Prefill-sized int4 MoE experts for gfx906.

At prefill each expert sees a few dozen tokens, which `fused_moe_kernel_gptq_awq` serves with padded
`tl.dot` tiles that gfx906 emulates in fp32 FMAs at ~1.4 TFLOPS. Here every lane owns a TN x TM block
of (output, token) pairs over one expert's sorted rows and a strip of quantization groups. Each packed
weight word becomes four fp16 pairs (1024 + nibble, via the exponent bits); subtracting 1024 + zero
point is exact and the scale multiply rounds once, so the dequantized weights equal the reference's
bit for bit. The pairs hold nibbles k and k + 4 of a word, so the activations are reordered to match
within every eight elements before the first GEMM, and the first GEMM stores its outputs in that order
so the activation between the two GEMMs needs no reorder.
"""

import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna3

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.gfx906_moe_decode import swiglu
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.triton_utils import triton

logger = init_logger(__name__)

GROUP = 32
WORDS_PER_GROUP = gl.constexpr(GROUP // 8)


@gluon.jit
def _dot2(a, b, c):
    return gl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _dequant(q, zero_pair, scale_pair):
    return gl.inline_asm_elementwise(
        "v_pk_add_f16 $0, $1, $2 neg_lo:[0,1] neg_hi:[0,1]\n\tv_pk_mul_f16 $0, $0, $3", "=&v,v,v,v",
        [q, zero_pair, scale_pair], dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit
def _reordered_column(n):
    return (n & ~7) | ((n & 3) << 1) | ((n >> 2) & 1)


@gluon.jit
def _split4(v, layout: gl.constexpr):
    a, b = gl.split(gl.reshape(v, [v.shape[0], v.shape[1], 2, 2]))
    v0, v2 = gl.split(a)
    v1, v3 = gl.split(b)
    return (gl.convert_layout(v0, layout), gl.convert_layout(v1, layout), gl.convert_layout(v2, layout),
            gl.convert_layout(v3, layout))


@gluon.jit
def _moe_int4_tiled_kernel(
    x_ptr, w_ptr, s_ptr, z_ptr, sorted_ptr, expert_ptr, padded_ptr, tw_ptr, y_ptr,
    N, G, num_pairs, stride_xm2, stride_we4, stride_wn4, stride_se, stride_sn, stride_ze, stride_zn,
    stride_ym,
    TOP_K: gl.constexpr, HAS_ZP: gl.constexpr, MUL_WEIGHT: gl.constexpr, REORDER_OUT: gl.constexpr,
    TN: gl.constexpr, TM: gl.constexpr, WN: gl.constexpr, WM: gl.constexpr, WK: gl.constexpr,
    WARPS_K: gl.constexpr,
):
    NW: gl.constexpr = gl.num_warps()
    L4: gl.constexpr = gl.BlockedLayout([TN, TM, 1, 4], [WN, WM, WK, 1], [NW // WARPS_K, 1, WARPS_K, 1],
                                        [3, 2, 1, 0])
    L3: gl.constexpr = gl.SliceLayout(3, L4)
    LW: gl.constexpr = gl.SliceLayout(1, L3)
    LX: gl.constexpr = gl.SliceLayout(0, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    LW4: gl.constexpr = gl.SliceLayout(1, L4)
    LX4: gl.constexpr = gl.SliceLayout(0, L4)
    BLOCK_N: gl.constexpr = TN * WN * (NW // WARPS_K)
    KT: gl.constexpr = WK * WARPS_K
    ROWS: gl.constexpr = TM * WM

    pid_m = gl.program_id(1)
    if pid_m * ROWS >= gl.load(padded_ptr):
        return
    expert = gl.load(expert_ptr + pid_m)
    n0 = gl.program_id(0) * BLOCK_N

    m_x = gl.arange(0, ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, LX4)))
    pair_x = gl.load(sorted_ptr + pid_m * ROWS + m_x)
    x_row = gl.where(pair_x < num_pairs, pair_x // TOP_K, 0)
    kx = gl.arange(0, KT, layout=gl.SliceLayout(0, gl.SliceLayout(2, LX4)))
    jx = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LX4)))
    x_off = (gl.expand_dims(gl.expand_dims(x_row * stride_xm2, 1) + gl.expand_dims(kx * (4 * WORDS_PER_GROUP), 0), 2)
             + gl.expand_dims(gl.expand_dims(jx, 0), 0))
    x_off = gl.max_contiguous(gl.multiple_of(x_off, [1, 1, 4]), [1, 1, 4])

    n_w = gl.minimum(n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LW)), N - 1)
    kw = gl.arange(0, KT, layout=gl.SliceLayout(0, LW))
    s_off = gl.expand_dims(n_w * stride_sn, 1) + gl.expand_dims(kw, 0)
    z_off = gl.expand_dims((n_w // 2) * stride_zn, 1) + gl.expand_dims(kw, 0)
    z_shift = gl.expand_dims((n_w % 2) * 4, 1)
    n_w4 = gl.minimum(n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, gl.SliceLayout(2, LW4))), N - 1)
    kw4 = gl.arange(0, KT, layout=gl.SliceLayout(0, gl.SliceLayout(2, LW4)))
    uw = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LW4)))
    w_off = (gl.expand_dims(gl.expand_dims(n_w4 * stride_wn4, 1) + gl.expand_dims(kw4 * WORDS_PER_GROUP, 0), 2)
             + gl.expand_dims(gl.expand_dims(uw, 0), 0))
    w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 1, 4]), [1, 1, 4])

    loaded = gl.maximum(expert, 0).to(gl.int64)
    w32 = w_ptr.to(gl.pointer_type(gl.int32)) + loaded * stride_we4
    x32 = x_ptr.to(gl.pointer_type(gl.int32))
    s16 = s_ptr.to(gl.pointer_type(gl.int16)) + loaded * stride_se
    z8 = z_ptr.to(gl.pointer_type(gl.uint8)) + loaded * stride_ze

    acc = gl.zeros((BLOCK_N, ROWS, KT), gl.float32, L3)
    for g0 in range(0, G, KT):
        s = cdna3.buffer_load(s16 + g0, s_off).to(gl.int32) & 0xFFFF
        scale_pair = s | (s << 16)
        if HAS_ZP:
            z = (cdna3.buffer_load(z8 + g0, z_off).to(gl.int32) >> z_shift) & 0xF
        else:
            z = gl.full((BLOCK_N, KT), 8, gl.int32, LW)
        zero_pair = (z | (z << 16)) | 0x64006400
        words = _split4(cdna3.buffer_load(w32 + g0 * WORDS_PER_GROUP, w_off), LW)
        for u in gl.static_range(WORDS_PER_GROUP):
            xs = _split4(cdna3.buffer_load(x32 + (g0 * WORDS_PER_GROUP + u) * 4, x_off), LX)
            for j in gl.static_range(4):
                q = ((words[u] >> (4 * j)) & 0x000F000F) | 0x64006400
                d = _dequant(q, zero_pair, scale_pair)
                acc = _dot2(gl.expand_dims(d, 1), gl.expand_dims(xs[j], 0), acc)

    out = gl.sum(acc, axis=2)
    n_y = n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LY))
    m_y = gl.arange(0, ROWS, layout=gl.SliceLayout(0, LY))
    pair_y = gl.load(sorted_ptr + pid_m * ROWS + m_y)
    valid = pair_y < num_pairs
    if MUL_WEIGHT:
        out *= gl.expand_dims(gl.load(tw_ptr + pair_y, mask=valid, other=0.0).to(gl.float32), 0)
    col = _reordered_column(n_y) if REORDER_OUT else n_y
    if expert < 0:
        out = gl.zeros_like(out)
    gl.store(y_ptr + gl.expand_dims(pair_y, 0) * stride_ym + gl.expand_dims(col, 1),
             out.to(y_ptr.dtype.element_ty), mask=gl.expand_dims(n_y < N, 1) & gl.expand_dims(valid, 0))


TILED: dict[tuple[int, int], dict[int, tuple[int, int, int, int, int, int, int]]] = {
    (320, 2560): {2: (8, 8, 4, 1, 16, 1, 2), 4: (8, 8, 4, 1, 16, 1, 2), 8: (8, 8, 4, 1, 16, 1, 2), 16: (8, 8, 4, 1, 16, 1, 2), 40: (8, 8, 4, 1, 16, 1, 2)},
    (768, 1536): {8: (8, 8, 8, 1, 8, 1, 1), 16: (8, 8, 8, 1, 8, 1, 1), 32: (8, 8, 8, 1, 8, 1, 1), 64: (8, 8, 8, 1, 8, 1, 1)},
    (1536, 384): {8: (8, 8, 16, 1, 4, 1, 4), 16: (8, 8, 16, 1, 4, 1, 4), 32: (8, 8, 16, 1, 4, 1, 4)},
    (2560, 160): {2: (4, 8, 64, 1, 1, 1, 2), 4: (4, 8, 64, 1, 1, 1, 2), 8: (4, 8, 64, 1, 1, 1, 2), 16: (2, 8, 64, 1, 1, 1, 2), 40: (4, 8, 32, 2, 1, 1, 4)},
}

DEFAULT_SHAPE = (2, 8, 64, 1, 1, 1, 2)


def reorder_pairs(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    return x.view(m, k // 8, 2, 4).transpose(2, 3).reshape(m, k)


def _shape_for(n: int, k: int, tokens_per_expert: int) -> tuple[int, int, int, int, int, int, int]:
    by_tokens = TILED.get((n, k))
    if not by_tokens:
        return DEFAULT_SHAPE
    fitting = [t for t in by_tokens if t <= tokens_per_expert]
    return by_tokens[max(fitting) if fitting else min(by_tokens)]


def launch(x, w, scale, zero, topk_weights, sorted_ids, expert_ids, padded, top_k, num_pairs, out,
           shape, reorder_out):
    tn, tm, wn, wm, wk, warps_k, num_warps = shape
    n, groups = w.size(1), scale.size(2)
    block_n = tn * wn * (num_warps // warps_k)
    z = zero if zero is not None else w
    tw = topk_weights if topk_weights is not None else scale
    grid = (triton.cdiv(n, block_n), triton.cdiv(sorted_ids.numel(), tm * wm))
    _moe_int4_tiled_kernel[grid](
        x, w, scale, z, sorted_ids, expert_ids, padded, tw, out,
        n, groups, num_pairs, x.stride(0) // 2, w.stride(0) // 4, w.stride(1) // 4,
        scale.stride(0), scale.stride(1), z.stride(0), z.stride(1) if zero is not None else 0,
        out.stride(0),
        TOP_K=top_k, HAS_ZP=zero is not None, MUL_WEIGHT=topk_weights is not None,
        REORDER_OUT=reorder_out, TN=tn, TM=tm, WN=wn, WM=wm, WK=wk, WARPS_K=warps_k,
        num_warps=num_warps,
    )


def _vector_aligned(t: torch.Tensor) -> bool:
    return (t.data_ptr() % 16 == 0 and t.stride(-1) == 1
            and all(st * t.element_size() % 16 == 0 for st in t.stride()[:-1]))


def prefill_experts_apply(group_size: int, hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                          w1_scale: torch.Tensor, w2_scale: torch.Tensor, w1_zp: torch.Tensor | None,
                          w2_zp: torch.Tensor | None) -> bool:
    return (group_size == GROUP and hidden_states.dtype == torch.float16 and hidden_states.is_contiguous()
            and hidden_states.size(1) % GROUP == 0 and w2.size(2) * 2 % GROUP == 0
            and _vector_aligned(hidden_states) and _vector_aligned(w1) and _vector_aligned(w2)
            and all(t is None or t.stride(-1) == 1 for t in (w1_scale, w2_scale, w1_zp, w2_zp)))


def prefill_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    out: torch.Tensor | None = None,
    clamp_limit: float | None = None,
) -> torch.Tensor:
    logger.info_once("gfx906 fast path: register-tiled int4 MoE experts at prefill")
    m, hidden = hidden_states.shape
    top_k = topk_ids.size(1)
    num_experts, gate_up = w1.size(0), w1.size(1)
    inter = gate_up // 2
    pairs = m * top_k
    tokens_per_expert = pairs // num_experts
    shape1 = shapes[0] if shapes else _shape_for(gate_up, hidden, tokens_per_expert)
    shape2 = shapes[1] if shapes else _shape_for(hidden, inter, tokens_per_expert)
    rows1, rows2 = shape1[1] * shape1[3], shape2[1] * shape2[3]
    aligned = {rows: moe_align_block_size(topk_ids, rows, num_experts) for rows in {rows1, rows2}}
    weights = topk_weights.reshape(-1)
    if not weights.is_contiguous():
        weights = weights.contiguous()

    x = reorder_pairs(hidden_states)
    cache1 = torch.empty(pairs, gate_up, dtype=hidden_states.dtype, device=hidden_states.device)
    launch(x, w1, w1_scale, w1_zp, None, *aligned[rows1], top_k, pairs, cache1, shape1, True)
    cache2 = torch.empty(pairs, inter, dtype=hidden_states.dtype, device=hidden_states.device)
    swiglu(cache2, cache1, clamp_limit)
    cache3 = torch.empty(m, top_k, hidden, dtype=hidden_states.dtype, device=hidden_states.device)
    launch(cache2, w2, w2_scale, w2_zp, weights, *aligned[rows2], 1, pairs,
           cache3.view(pairs, hidden), shape2, False)
    if out is None:
        out = torch.empty_like(hidden_states)
    ops.moe_sum(cache3, out)
    return out
