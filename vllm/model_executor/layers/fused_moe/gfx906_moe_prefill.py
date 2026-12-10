"""Prefill-sized int4 MoE experts for gfx906.

At prefill each expert sees a few dozen tokens, which `fused_moe_kernel_gptq_awq` serves with padded
`tl.dot` tiles that gfx906 emulates in fp32 FMAs at ~1.4 TFLOPS. Here every lane owns a TN x TM block
of (output, token) pairs over one expert's sorted rows and a strip of quantization groups. Each packed
weight word becomes four fp16 pairs (1024 + nibble, via the exponent bits); subtracting 1024 + zero
point is exact and the scale multiply rounds once, so the dequantized weights equal the reference's
bit for bit. The pairs hold nibbles k and k + 4 of a word, so the activations are reordered to match
within every eight elements before the first GEMM, and the first GEMM stores its outputs in that order
so the activation between the two GEMMs needs no reorder.

Hy4-flash's expert shapes (`EXPERT_TILE`) take the expert-tile kernels instead, because the kernel above
dequantizes each weight pair for only TM tokens and loads every activation once per lane along N, which
held it to ~6 TFLOP/s at one wave per SIMD. There an expert's sorted rows are cut into tiles of
`TILE_TOKENS`, and each lane owns TN weight rows for every token of a tile, so a dequantized pair feeds a
whole tile. The activations a wave multiplies are the same in every lane: `_stage_tile_activations`
copies each tile's rows transposed, k-pair by token, and the GEMM reads them through a constant-space
pointer so that they arrive by scalar loads and enter `v_dot2_f32_f16` as its SGPR operand. Nibbles 1/5
and 3/7 of a word are read in place as 1024 + 16 n, which saves the shift; the factor 16 survives the
exact zero-point subtraction and the scale multiply, and the staged activation pairs at those positions
are divided by 16 to cancel it, exact unless that makes them subnormal. A tile with at most half its
rows live runs at half width. Below `EXPERT_TILE_MIN_TOKENS` tokens per expert most tiles are
half empty and the register-tiled kernel is faster. The gate-up GEMM keeps a gate row and its up row in the same lane and
applies the SwiGLU as it stores, writing the activation already staged for the down GEMM, whose
epilogue applies the routed weight and scatters by pair.
"""

import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna3

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.gfx906_moe_decode import swiglu
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

GROUP = 32
WORDS_PER_GROUP = gl.constexpr(GROUP // 8)
PAIRS_PER_GROUP = gl.constexpr(GROUP // 2)
TILE_TOKENS = 32
STAGE_PAIRS = 64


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


@gluon.jit
def _dot2_uniform(w, x, acc):
    return gl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,s,0", [w, x, acc],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _dequant_masked(word, mask, magic, zero_pair, scale_pair):
    return gl.inline_asm_elementwise(
        "v_and_or_b32 $0, $1, $2, $3\n\tv_pk_add_f16 $0, $0, $4 neg_lo:[0,1] neg_hi:[0,1]\n\t"
        "v_pk_mul_f16 $0, $0, $5", "=&v,v,s,v,v,v", [word, mask, magic, zero_pair, scale_pair],
        dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit
def _row_words(v, layout: gl.constexpr):
    a, b = gl.split(gl.reshape(v, [v.shape[0], 2, 2]))
    v0, v2 = gl.split(a)
    v1, v3 = gl.split(b)
    return (gl.convert_layout(v0, layout), gl.convert_layout(v1, layout), gl.convert_layout(v2, layout),
            gl.convert_layout(v3, layout))


@gluon.jit
def _group_weights(w32, w_off, s16, s_off, z8, z_off, z_shift, g, HAS_ZP: gl.constexpr,
                   LROW: gl.constexpr):
    words = _row_words(cdna3.buffer_load(w32 + g * WORDS_PER_GROUP, w_off), LROW)
    s = cdna3.buffer_load(s16 + g, s_off).to(gl.int32) & 0xFFFF
    if HAS_ZP:
        z = (cdna3.buffer_load(z8 + g, z_off).to(gl.int32) >> z_shift) & 0xF
    else:
        z = gl.full(s.shape, 8, gl.int32, LROW)
    return words, s | (s << 16), (z | (z << 16)) | 0x64006400, ((z << 4) | (z << 20)) | 0x64006400


@gluon.jit
def _accumulate_word(acc, word, x_words, x_off, zero_even, zero_odd, scale_pair, low, high, magic,
                     T: gl.constexpr):
    shifted = word >> 8
    for j in gl.static_range(4):
        source = word if j < 2 else shifted
        mask = low if j % 2 == 0 else high
        zero = zero_even if j % 2 == 0 else zero_odd
        d = _dequant_masked(source, mask, magic, zero, scale_pair)
        x = gl.load(x_words + x_off + j * T)
        acc = _dot2_uniform(gl.expand_dims(d, 1), gl.expand_dims(x, 0), acc)
    return acc


@gluon.jit
def _expert_tile(x_ptr, w_ptr, s_ptr, z_ptr, sorted_ptr, tw_ptr, y_ptr, tile, expert,
                 N, G, num_pairs, stride_we4, stride_wn4, stride_se, stride_sn, stride_ze, stride_zn,
                 stride_ym, GATE_UP: gl.constexpr, HAS_ZP: gl.constexpr, CLAMP: gl.constexpr,
                 LIMIT: gl.constexpr, TN: gl.constexpr, TT: gl.constexpr, T: gl.constexpr):
    NW: gl.constexpr = gl.num_warps()
    LACC: gl.constexpr = gl.BlockedLayout([TN, TT], [64, 1], [NW, 1], [1, 0])
    LROW: gl.constexpr = gl.SliceLayout(1, LACC)
    LTOK: gl.constexpr = gl.SliceLayout(0, LACC)
    LW: gl.constexpr = gl.BlockedLayout([TN, 4], [64, 1], [NW, 1], [1, 0])
    BLOCK: gl.constexpr = TN * 64 * NW
    n0 = gl.program_id(0) * BLOCK
    loaded = gl.maximum(expert, 0).to(gl.int64)

    rows_w = n0 + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, LW))
    w_off = gl.expand_dims(rows_w * stride_wn4, 1) + gl.expand_dims(gl.arange(0, 4, layout=gl.SliceLayout(0, LW)), 0)
    w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
    rows = n0 + gl.arange(0, BLOCK, layout=LROW)
    s_off = rows * stride_sn
    z_off = (rows // 2) * stride_zn
    z_shift = (rows % 2) * 4
    w32 = w_ptr.to(gl.pointer_type(gl.int32)) + loaded * stride_we4
    s16 = s_ptr.to(gl.pointer_type(gl.int16)) + loaded * stride_se
    z8 = z_ptr.to(gl.pointer_type(gl.uint8)) + loaded * stride_ze
    w32_up = w32 + N * stride_wn4
    s16_up = s16 + N * stride_sn
    z8_up = z8 + (N // 2) * stride_zn

    pair_count = G * PAIRS_PER_GROUP
    x_words = (x_ptr.to(gl.int64, bitcast=True).to(gl.pointer_type(gl.int32, 4), bitcast=True)
               + tile * (pair_count * T))
    t = gl.arange(0, TT, layout=LTOK)
    low = gl.full([BLOCK], 0x000F000F, gl.int32, LROW)
    high = gl.full([BLOCK], 0x00F000F0, gl.int32, LROW)
    magic = gl.full([BLOCK], 0x64006400, gl.int32, LROW)

    acc = gl.zeros((BLOCK, TT), gl.float32, LACC)
    acc_up = gl.zeros((BLOCK, TT), gl.float32, LACC)
    for g in range(G):
        words, scale_pair, zero_even, zero_odd = _group_weights(w32, w_off, s16, s_off, z8, z_off, z_shift, g,
                                                                HAS_ZP, LROW)
        if GATE_UP:
            words_up, scale_up, zero_even_up, zero_odd_up = _group_weights(w32_up, w_off, s16_up, s_off, z8_up,
                                                                           z_off, z_shift, g, HAS_ZP, LROW)
        for u in gl.static_range(WORDS_PER_GROUP):
            x_off = (g * PAIRS_PER_GROUP + u * 4) * T + t
            acc = _accumulate_word(acc, words[u], x_words, x_off, zero_even, zero_odd, scale_pair, low, high,
                                   magic, T)
            if GATE_UP:
                acc_up = _accumulate_word(acc_up, words_up[u], x_words, x_off, zero_even_up, zero_odd_up,
                                          scale_up, low, high, magic, T)

    if GATE_UP:
        gate = acc.to(gl.float16).to(gl.float32)
        up = acc_up.to(gl.float16).to(gl.float32)
        if CLAMP:
            gate = gl.minimum(gate, LIMIT)
            up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
        act = (gate / (1.0 + gl.exp(-gate))).to(gl.float16) * up.to(gl.float16)
        unshift = gl.where(rows % 2 == 1, 0.0625, 1.0).to(gl.float16)
        act = act * gl.expand_dims(unshift, 1)
        if expert < 0:
            act = gl.zeros_like(act)
        in_block = rows % 8
        pair = 4 * (rows // 8) + in_block % 4
        out_pairs = N // 2
        offset = ((tile * out_pairs + gl.expand_dims(pair, 1)) * T + gl.expand_dims(t, 0)) * 2 + gl.expand_dims(
            in_block // 4, 1)
        gl.store(y_ptr + offset, act.to(y_ptr.dtype.element_ty))
    else:
        pair_t = gl.load(sorted_ptr + tile * T + t)
        valid = pair_t < num_pairs
        routed = gl.load(tw_ptr + pair_t, mask=valid, other=0.0).to(gl.float32)
        out = acc * gl.expand_dims(routed, 0)
        if expert < 0:
            out = gl.zeros_like(out)
        gl.store(y_ptr + gl.expand_dims(pair_t, 0) * stride_ym + gl.expand_dims(rows, 1),
                 out.to(y_ptr.dtype.element_ty), mask=gl.expand_dims(rows < N, 1) & gl.expand_dims(valid, 0))


@gluon.jit
def _moe_int4_expert_tile_kernel(
    x_ptr, w_ptr, s_ptr, z_ptr, sorted_ptr, expert_ptr, padded_ptr, tw_ptr, y_ptr,
    N, G, num_pairs, stride_we4, stride_wn4, stride_se, stride_sn, stride_ze, stride_zn, stride_ym,
    GATE_UP: gl.constexpr, HAS_ZP: gl.constexpr, CLAMP: gl.constexpr, LIMIT: gl.constexpr,
    TN: gl.constexpr, T: gl.constexpr,
):
    tile = gl.program_id(1)
    if tile * T >= gl.load(padded_ptr):
        return
    expert = gl.load(expert_ptr + tile)
    LT: gl.constexpr = gl.BlockedLayout([T], [64], [gl.num_warps()], [0])
    live = gl.sum((gl.load(sorted_ptr + tile * T + gl.arange(0, T, layout=LT)) < num_pairs).to(gl.int32), axis=0)
    if live > T // 2:
        _expert_tile(x_ptr, w_ptr, s_ptr, z_ptr, sorted_ptr, tw_ptr, y_ptr, tile, expert, N, G, num_pairs,
                     stride_we4, stride_wn4, stride_se, stride_sn, stride_ze, stride_zn, stride_ym,
                     GATE_UP, HAS_ZP, CLAMP, LIMIT, TN, T, T)
    else:
        _expert_tile(x_ptr, w_ptr, s_ptr, z_ptr, sorted_ptr, tw_ptr, y_ptr, tile, expert, N, G, num_pairs,
                     stride_we4, stride_wn4, stride_se, stride_sn, stride_ze, stride_zn, stride_ym,
                     GATE_UP, HAS_ZP, CLAMP, LIMIT, TN, T // 2, T)


@triton.jit
def _stage_tile_activations(x_ptr, sorted_ptr, padded_ptr, out_ptr, num_pairs, stride_xm, pair_count,
                            TOP_K: tl.constexpr, T: tl.constexpr, BLOCK_P: tl.constexpr):
    tile = tl.program_id(0)
    if tile * T >= tl.load(padded_ptr):
        return
    t = tl.arange(0, T)
    pair = tl.load(sorted_ptr + tile * T + t)
    valid = pair < num_pairs
    row = tl.where(valid, pair // TOP_K, 0).to(tl.int64)
    p = tl.program_id(1) * BLOCK_P + tl.arange(0, BLOCK_P)
    in_range = p < pair_count
    k_low = 8 * (p // 4) + p % 4
    mask = in_range[:, None] & valid[None, :]
    low = tl.load(x_ptr + row[None, :] * stride_xm + k_low[:, None], mask=mask, other=0.0)
    high = tl.load(x_ptr + row[None, :] * stride_xm + k_low[:, None] + 4, mask=mask, other=0.0)
    unshift = tl.where(p % 2 == 1, 0.0625, 1.0).to(tl.float16)[:, None]
    low = (low * unshift).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    high = (high * unshift).to(tl.int16, bitcast=True).to(tl.int32) << 16
    tl.store(out_ptr + (tile * pair_count + p[:, None]) * T + t[None, :], low | high, mask=in_range[:, None])


TILED: dict[tuple[int, int], dict[int, tuple[int, int, int, int, int, int, int]]] = {
    (320, 2560): {2: (8, 8, 4, 1, 16, 1, 2), 4: (8, 8, 4, 1, 16, 1, 2), 8: (8, 8, 4, 1, 16, 1, 2), 16: (8, 8, 4, 1, 16, 1, 2), 40: (8, 8, 4, 1, 16, 1, 2)},
    (768, 1536): {8: (8, 8, 8, 1, 8, 1, 1), 16: (8, 8, 8, 1, 8, 1, 1), 32: (8, 8, 8, 1, 8, 1, 1), 64: (8, 8, 8, 1, 8, 1, 1)},
    (1536, 384): {8: (8, 8, 16, 1, 4, 1, 4), 16: (8, 8, 16, 1, 4, 1, 4), 32: (8, 8, 16, 1, 4, 1, 4)},
    (2560, 160): {2: (4, 8, 64, 1, 1, 1, 2), 4: (4, 8, 64, 1, 1, 1, 2), 8: (4, 8, 64, 1, 1, 1, 2), 16: (2, 8, 64, 1, 1, 1, 2), 40: (4, 8, 32, 2, 1, 1, 4)},
}

DEFAULT_SHAPE = (2, 8, 64, 1, 1, 1, 2)

EXPERT_TILE: dict[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    (1536, 768): ((1, 1, 0), (1, 1, 4)),
}
EXPERT_TILE_MIN_TOKENS = 32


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


def stage_tile_activations(x: torch.Tensor, sorted_ids: torch.Tensor, padded: torch.Tensor, top_k: int,
                           num_pairs: int) -> torch.Tensor:
    tiles = sorted_ids.numel() // TILE_TOKENS
    pair_count = x.size(1) // 2
    staged = torch.empty(tiles, pair_count, TILE_TOKENS, dtype=torch.int32, device=x.device)
    _stage_tile_activations[(tiles, triton.cdiv(pair_count, STAGE_PAIRS))](
        x, sorted_ids, padded, staged, num_pairs, x.stride(0), pair_count,
        TOP_K=top_k, T=TILE_TOKENS, BLOCK_P=STAGE_PAIRS, num_warps=4,
    )
    return staged


def launch_expert_tile(x_tiles, w, scale, zero, topk_weights, sorted_ids, expert_ids, padded, num_pairs, out,
                       n, gate_up, shape, clamp_limit):
    tn, num_warps, waves_per_eu = shape
    block_n = tn * 64 * num_warps
    assert n % block_n == 0, (n, block_n)
    z = zero if zero is not None else w
    tw = topk_weights if topk_weights is not None else scale
    _moe_int4_expert_tile_kernel[(n // block_n, sorted_ids.numel() // TILE_TOKENS)](
        x_tiles, w, scale, z, sorted_ids, expert_ids, padded, tw, out,
        n, scale.size(2), num_pairs, w.stride(0) // 4, w.stride(1) // 4, scale.stride(0), scale.stride(1),
        z.stride(0), z.stride(1) if zero is not None else 0, out.stride(0) if not gate_up else 0,
        GATE_UP=gate_up, HAS_ZP=zero is not None, CLAMP=clamp_limit is not None,
        LIMIT=float(clamp_limit) if clamp_limit is not None else 0.0, TN=tn, T=TILE_TOKENS,
        num_warps=num_warps, waves_per_eu=waves_per_eu,
    )


def expert_tile_experts(hidden_states, w1, w2, w1_scale, w2_scale, w1_zp, w2_zp, topk_weights, topk_ids,
                        out, clamp_limit, shapes):
    m, hidden = hidden_states.shape
    top_k = topk_ids.size(1)
    num_experts, gate_up = w1.size(0), w1.size(1)
    inter = gate_up // 2
    pairs = m * top_k
    sorted_ids, expert_ids, padded = moe_align_block_size(topk_ids, TILE_TOKENS, num_experts)
    if sorted_ids.numel() % TILE_TOKENS:
        sorted_ids = torch.nn.functional.pad(sorted_ids, (0, TILE_TOKENS - sorted_ids.numel() % TILE_TOKENS),
                                             value=pairs)
    weights = topk_weights.reshape(-1)
    if not weights.is_contiguous():
        weights = weights.contiguous()
    staged = stage_tile_activations(hidden_states, sorted_ids, padded, top_k, pairs)
    act = torch.empty(staged.size(0), inter // 2, TILE_TOKENS, dtype=torch.int32, device=hidden_states.device)
    launch_expert_tile(staged, w1, w1_scale, w1_zp, None, sorted_ids, expert_ids, padded, pairs,
                       act.view(torch.float16), inter, True, shapes[0], clamp_limit)
    cache3 = torch.empty(m, top_k, hidden, dtype=hidden_states.dtype, device=hidden_states.device)
    launch_expert_tile(act, w2, w2_scale, w2_zp, weights, sorted_ids, expert_ids, padded, pairs,
                       cache3.view(pairs, hidden), hidden, False, shapes[1], clamp_limit)
    if out is None:
        out = torch.empty_like(hidden_states)
    ops.moe_sum(cache3, out)
    return out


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
    tile_shapes: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
) -> torch.Tensor:
    m, hidden = hidden_states.shape
    if tile_shapes is None and not shapes and m * topk_ids.size(1) >= EXPERT_TILE_MIN_TOKENS * w1.size(0):
        tile_shapes = EXPERT_TILE.get((hidden, w1.size(1)))
    if tile_shapes:
        logger.info_once("gfx906 fast path: expert-tile int4 MoE experts at prefill")
        return expert_tile_experts(hidden_states, w1, w2, w1_scale, w2_scale, w1_zp, w2_zp, topk_weights,
                                   topk_ids, out, clamp_limit, tile_shapes)
    logger.info_once("gfx906 fast path: register-tiled int4 MoE experts at prefill")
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
