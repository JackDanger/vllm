# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse latent MLA at prefill on gfx906, on `v_dot2_f32_f16`.

The generic kernel (`sparse_mla._sparse_mla_kernel`) runs each row's heads against its selected
slots with `tl.dot`, which gfx906 lowers to FMA over operands replicated across lanes; at the prefill
launch it reached ~5% of the card's v_dot2 rate. Here one wave owns one query row and all its heads,
as the fork's QSA prefill kernel (`qwen4_exp/amd/ops/gfx906_qsa.py`) does: the row's queries are
staged once in LDS and read back as 16-byte vectors; Q K^T runs with selected slots across lanes and
the 576-wide latent row split four ways, each lane reading its slot's row as 16-byte vectors once
for every head. The softmax is online over tiles of slots, in fp32 and the log2 domain, with the
sink as the starting maximum and one unit of the normalizer, as in the generic kernel. P V runs with
the 512-wide latent value across lanes: two slots' values are interleaved into fp16 pairs so each
`v_dot2` multiplies a pair of fp16 probabilities by a pair of values. A program takes eight heads,
the most whose accumulators fit a wave's registers; more heads take more programs per row.

Window attention and the all-causal first chunk (`contiguous_mla`) run on it too: their rows'
slot lists are contiguous runs in the same format, and the slots a row shares with its neighbours
come back from L2.

The latent row of a slot is `[kv_c (512) | k_pe (64)]`; the value is its first 512 columns.
Selected slots are packed to the front of each row's index list, `counts` says how many are live,
and a slot below zero is dead. The result differs from the generic kernel only in summation order
and exp2 against exp.
"""

import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from vllm.logger import init_logger

logger = init_logger(__name__)

NEG_INF = gl.constexpr(-1.0e20)
LOG2E = 1.4426950408889634
LATENT = 512
ROW_WIDTH = 576
HEAD_BLOCK = 8
SLOTS_PER_LANE = 2


@gluon.jit
def _dot2(a, b, c):
    return gl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _low_halves(even, odd):
    return (even & 0xFFFF) | (odd << 16)


@gluon.jit
def _high_halves(even, odd):
    return ((even >> 16) & 0xFFFF) | (odd & -65536)


@gluon.jit
def _split4(v, layout: gl.constexpr):
    a, b = gl.split(gl.reshape(v, [v.shape[0], v.shape[1], 2, 2]))
    v0, v2 = gl.split(a)
    v1, v3 = gl.split(b)
    return (gl.convert_layout(v0, layout), gl.convert_layout(v1, layout), gl.convert_layout(v2, layout),
            gl.convert_layout(v3, layout))


@gluon.jit
def _selected_slots(indices_ptr, row, stride_indices, start, limit, layout: gl.constexpr,
                    BN: gl.constexpr):
    columns = start + gl.arange(0, BN, layout=layout)
    in_list = columns < limit
    slot = gl.load(indices_ptr + row * stride_indices + columns, mask=in_list, other=-1)
    return gl.maximum(slot, 0).to(gl.int64), in_list & (slot >= 0)


@gluon.jit
def _stage_query(q_words, row, stride_q_row, stride_q_head, live_heads, first_word, QUADS: gl.constexpr,
                 BLOCK_H: gl.constexpr, LQ3: gl.constexpr, SMEM: gl.constexpr):
    heads = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, gl.SliceLayout(2, LQ3)))
    quads = gl.arange(0, QUADS, layout=gl.SliceLayout(0, gl.SliceLayout(2, LQ3)))
    lanes = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LQ3)))
    offsets = (gl.expand_dims(gl.expand_dims((row * stride_q_row + heads * stride_q_head) // 2 + first_word, 1)
                              + gl.expand_dims(quads * 4, 0), 2)
               + gl.expand_dims(gl.expand_dims(lanes, 0), 0))
    values = gl.load(q_words + offsets, mask=gl.expand_dims(gl.expand_dims(heads < live_heads, 1), 2), other=0)
    return gl.allocate_shared_memory(gl.int32, [BLOCK_H, QUADS, 4], SMEM, values)


@gluon.jit
def _accumulate_scores(scores3, cache_words, k_base, q_smem, first_word, QUADS: gl.constexpr,
                       LQ3: gl.constexpr, LQE: gl.constexpr, LKE: gl.constexpr):
    for w in gl.static_range(0, QUADS, 4):
        ks = _split4(gl.load(cache_words + k_base + first_word + w * 4), LKE)
        qs = _split4(q_smem.slice(w, 4, dim=1).load(LQ3), LQE)
        for j in gl.static_range(4):
            scores3 = _dot2(gl.expand_dims(qs[j], 1), gl.expand_dims(ks[j], 0), scores3)
    return scores3


@gluon.jit
def _sparse_mla_prefill_kernel(
    q_ptr, cache_ptr, indices_ptr, counts_ptr, sinks_ptr, out_ptr,
    stride_q_row, stride_q_head, stride_indices, stride_out_row, stride_out_head,
    width_indices, scale_log2,
    HEADS: gl.constexpr, BLOCK_H: gl.constexpr, LORA: gl.constexpr, WIDTH: gl.constexpr,
    HAS_SINKS: gl.constexpr, TN: gl.constexpr,
):
    WORDS: gl.constexpr = WIDTH // 2
    VALUE_WORDS: gl.constexpr = LORA // 2
    LATENT_QUADS: gl.constexpr = VALUE_WORDS // 4
    ROPE_QUADS: gl.constexpr = (WORDS - VALUE_WORDS) // 4
    BN: gl.constexpr = TN * 16
    LQK: gl.constexpr = gl.BlockedLayout([BLOCK_H, TN, 1, 4], [1, 16, 4, 1], [1, 1, 1, 1], [3, 2, 1, 0])
    LS3: gl.constexpr = gl.SliceLayout(3, LQK)
    LQ3: gl.constexpr = gl.SliceLayout(1, LQK)
    LK3: gl.constexpr = gl.SliceLayout(0, LQK)
    LQE: gl.constexpr = gl.SliceLayout(1, LS3)
    LKE: gl.constexpr = gl.SliceLayout(0, LS3)
    LS: gl.constexpr = gl.SliceLayout(2, LS3)
    LK_SLOTS: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, LK3))
    LS_SLOTS: gl.constexpr = gl.SliceLayout(0, LS)
    LS_HEADS: gl.constexpr = gl.SliceLayout(1, LS)
    LO: gl.constexpr = gl.BlockedLayout([BLOCK_H, 2], [1, 64], [1, 1], [1, 0])
    LO_HEADS: gl.constexpr = gl.SliceLayout(1, LO)
    LO_WORDS: gl.constexpr = gl.SliceLayout(0, LO)
    LP: gl.constexpr = gl.BlockedLayout([1, BLOCK_H], [64, 1], [1, 1], [1, 0])
    LE: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [1, 1], [1, 0])
    LV: gl.constexpr = gl.BlockedLayout([2], [64], [1], [0])
    SMEM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    SMEM2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    row = gl.program_id(0).to(gl.int64)
    first_head = gl.program_id(1) * BLOCK_H
    if HEADS % BLOCK_H == 0:
        live_heads = BLOCK_H
    else:
        live_heads = HEADS - first_head
    q_ptr += first_head * stride_q_head
    sinks_ptr += first_head
    out_ptr += first_head * stride_out_head
    limit = gl.minimum(gl.load(counts_ptr + row), width_indices)

    q_words = q_ptr.to(gl.pointer_type(gl.int32))
    q_latent = _stage_query(q_words, row, stride_q_row, stride_q_head, live_heads, 0, LATENT_QUADS, BLOCK_H,
                            LQ3, SMEM)
    q_rope = _stage_query(q_words, row, stride_q_row, stride_q_head, live_heads, VALUE_WORDS, ROPE_QUADS,
                          BLOCK_H, LQ3, SMEM)
    p_smem = gl.allocate_shared_memory(gl.int32, [BN // 2, BLOCK_H], SMEM2)
    e_smem = gl.allocate_shared_memory(gl.int64, [BN // 2, 2], SMEM2)

    cache_words = cache_ptr.to(gl.pointer_type(gl.int32))
    lane_dk = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LK3)))
    vec_k = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LK3)))
    k_inner = gl.expand_dims(gl.expand_dims(lane_dk * 4, 0), 2) + gl.expand_dims(gl.expand_dims(vec_k, 0), 0)
    word_v = gl.arange(0, VALUE_WORDS, layout=LV)
    two = gl.arange(0, 2, layout=gl.SliceLayout(0, LE))

    heads_s = gl.arange(0, BLOCK_H, layout=LS_HEADS)
    if HAS_SINKS:
        sink = gl.load(sinks_ptr + heads_s, mask=heads_s < live_heads, other=0.0).to(gl.float32)
        max_value = sink * 1.4426950408889634
        normalizer = gl.full((BLOCK_H,), 1.0, gl.float32, LS_HEADS)
    else:
        max_value = gl.full((BLOCK_H,), NEG_INF, gl.float32, LS_HEADS)
        normalizer = gl.zeros((BLOCK_H,), gl.float32, LS_HEADS)
    acc_lo = gl.zeros((BLOCK_H, VALUE_WORDS), gl.float32, LO)
    acc_hi = gl.zeros((BLOCK_H, VALUE_WORDS), gl.float32, LO)

    for start in range(0, limit, BN):
        slot_k, _ = _selected_slots(indices_ptr, row, stride_indices, start, limit, LK_SLOTS, BN)
        k_base = gl.expand_dims(gl.expand_dims(slot_k * WORDS, 1), 2) + k_inner
        scores3 = gl.zeros((BLOCK_H, BN, 4), gl.float32, LS3)
        scores3 = _accumulate_scores(scores3, cache_words, k_base, q_latent, 0, LATENT_QUADS, LQ3, LQE, LKE)
        scores3 = _accumulate_scores(scores3, cache_words, k_base, q_rope, VALUE_WORDS, ROPE_QUADS, LQ3,
                                     LQE, LKE)
        scores = gl.sum(scores3, axis=2) * scale_log2

        slot_s, valid_s = _selected_slots(indices_ptr, row, stride_indices, start, limit, LS_SLOTS, BN)
        valid2 = gl.expand_dims(valid_s, 0)
        scores = gl.where(valid2, scores, NEG_INF)
        next_max = gl.maximum(max_value, gl.max(scores, axis=1))
        alpha = gl.exp2(max_value - next_max)
        probabilities = gl.where(valid2, gl.exp2(scores - gl.expand_dims(next_max, 1)), 0.0)
        normalizer = normalizer * alpha + gl.sum(probabilities, axis=1)
        max_value = next_max

        half = probabilities.to(gl.float16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        even, odd = gl.split(gl.reshape(half, [BLOCK_H, BN // 2, 2]))
        pairs = even | (odd << 16)
        v_rows = gl.where(valid_s, slot_s * WORDS, -1)
        gl.thread_barrier()
        p_smem.store(gl.convert_layout(gl.permute(pairs, [1, 0]), LP))
        e_smem.store(gl.convert_layout(gl.reshape(v_rows, [BN // 2, 2]), LE))
        gl.thread_barrier()

        alpha_o = gl.expand_dims(gl.convert_layout(alpha, LO_HEADS), 1)
        acc_lo = acc_lo * alpha_o
        acc_hi = acc_hi * alpha_o
        for pair in gl.static_range(BN // 2):
            p = gl.sum(p_smem.slice(pair, 1, dim=0).load(LP), axis=0)
            p = gl.expand_dims(gl.convert_layout(p, LO_HEADS), 1)
            pair_rows = gl.sum(e_smem.slice(pair, 1, dim=0).load(LE), axis=0)
            row_even = gl.sum(gl.where(two == 0, pair_rows, 0), axis=0)
            row_odd = gl.sum(gl.where(two == 1, pair_rows, 0), axis=0)
            off_even = gl.max_contiguous(gl.multiple_of(gl.maximum(row_even, 0) + word_v, [2]), [2])
            off_odd = gl.max_contiguous(gl.multiple_of(gl.maximum(row_odd, 0) + word_v, [2]), [2])
            v_even = gl.load(cache_words + off_even, mask=(row_even >= 0) & (word_v >= 0), other=0)
            v_odd = gl.load(cache_words + off_odd, mask=(row_odd >= 0) & (word_v >= 0), other=0)
            lo = gl.expand_dims(gl.convert_layout(_low_halves(v_even, v_odd), LO_WORDS), 0)
            hi = gl.expand_dims(gl.convert_layout(_high_halves(v_even, v_odd), LO_WORDS), 0)
            acc_lo = _dot2(p, lo, acc_lo)
            acc_hi = _dot2(p, hi, acc_hi)

    norm = gl.expand_dims(gl.convert_layout(normalizer, LO_HEADS), 1)
    divisor = gl.where(norm > 0, norm, 1.0)
    out_lo = acc_lo / divisor
    out_hi = acc_hi / divisor
    heads_o = gl.arange(0, BLOCK_H, layout=LO_HEADS)
    words_o = gl.arange(0, VALUE_WORDS, layout=LO_WORDS)
    out_base = (out_ptr + row * stride_out_row + gl.expand_dims(heads_o * stride_out_head, 1)
                + gl.expand_dims(words_o * 2, 0))
    head_mask = gl.expand_dims(heads_o < live_heads, 1) & gl.expand_dims(words_o >= 0, 0)
    gl.store(out_base, out_lo.to(out_ptr.dtype.element_ty), mask=head_mask)
    gl.store(out_base + 1, out_hi.to(out_ptr.dtype.element_ty), mask=head_mask)


def _even_strides(t: torch.Tensor, dims: int) -> bool:
    return all(st % 2 == 0 for st in t.stride()[:dims]) and t.stride(-1) == 1 and t.data_ptr() % 4 == 0


def prefill_applies(q: torch.Tensor, cache: torch.Tensor, out: torch.Tensor, lora: int) -> bool:
    """Whether `sparse_mla_prefill` handles these shapes: fp16 512 + 64 latent rows, at most
    and every row, head and cache row starting on a 4-byte boundary."""
    return (
        q.dtype == cache.dtype == out.dtype == torch.float16
        and lora == LATENT
        and q.shape[2] == ROW_WIDTH
        and cache.shape[-1] == ROW_WIDTH
        and cache.is_contiguous()
        and _even_strides(q, 2)
        and _even_strides(out, 2)
        and cache.data_ptr() % 4 == 0
    )


def sparse_mla_prefill(
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    sinks: torch.Tensor | None,
    scale: float,
    out: torch.Tensor,
    tn: int = SLOTS_PER_LANE,
) -> torch.Tensor:
    """`sparse_mla` for prefill-sized batches, or `contiguous_mla` for any batch: each row attends over its
    own slot list, `HEAD_BLOCK` heads per program; requires `prefill_applies`."""
    logger.info_once("gfx906 fast path: v_dot2 sparse MLA at prefill")
    num_tokens, heads, _ = q.shape
    if num_tokens:
        block_h = min(HEAD_BLOCK, max(2, 1 << (heads - 1).bit_length()))
        _sparse_mla_prefill_kernel[(num_tokens, -(-heads // block_h))](
            q, cache, indices, counts, sinks if sinks is not None else q, out,
            q.stride(0), q.stride(1), indices.stride(0), out.stride(0), out.stride(1),
            indices.shape[1], scale * LOG2E,
            HEADS=heads, BLOCK_H=block_h, LORA=LATENT, WIDTH=ROW_WIDTH,
            HAS_SINKS=sinks is not None, TN=tn, num_warps=1,
        )
    return out
