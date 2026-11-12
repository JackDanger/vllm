"""QSA attention kernels for gfx906: the indexer's scores and sparse attention at prefill.

The generic sparse kernel computes each query row's grouped heads against its selected tokens with
`tl.dot`, which gfx906 lowers to `v_dot2` over operands replicated across lanes; at the prefill launch
shape it holds 256 VGPRs and spills. Here one wave owns one (row, KV head). Q K^T runs with tokens
across lanes and the head dimension split four ways, the query staged once in LDS and read back as
16-byte vectors, K read as 16-byte vectors per lane. The softmax is online over tiles of selected
tokens, as in the generic kernel, with the same fp32 scores and fp16 probabilities. P V runs with the
head dimension across lanes: two selected tokens' values are interleaved into fp16 pairs so each
`v_dot2` multiplies a pair of probabilities by a pair of values.

The indexer scores two query rows' four heads (eight vectors) against each tile of compressed keys
with the same Q K^T layout, in fp32 like the generic kernel, which differs only in summation order.
"""

import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from vllm.logger import init_logger
from vllm.triton_utils import triton

logger = init_logger(__name__)



NEG_INF = gl.constexpr(-1.0e20)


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
def _token_rows(indices_ptr, table_ptr, row, request, live, stride_indices_row, stride_table_req,
                num_cache_blocks, start, layout: gl.constexpr, BN: gl.constexpr, TOPK: gl.constexpr,
                PAGE_SIZE: gl.constexpr, PAGE_TABLE_WIDTH: gl.constexpr):
    columns = start + gl.arange(0, BN, layout=layout)
    token = gl.load(indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1)
    safe_token = gl.maximum(token, 0)
    page = safe_token // PAGE_SIZE
    valid = live & (token >= 0) & (page < PAGE_TABLE_WIDTH)
    physical = gl.load(table_ptr + request * stride_table_req + gl.minimum(page, PAGE_TABLE_WIDTH - 1),
                       mask=valid, other=-1)
    valid &= (physical >= 0) & (physical < num_cache_blocks)
    return gl.maximum(physical, 0).to(gl.int64), safe_token % PAGE_SIZE, valid


@gluon.jit
def _qsa_sparse_prefill_kernel(
    q_ptr, k_ptr, v_ptr, indices_ptr, table_ptr, token_to_req_ptr, out_ptr,
    stride_q_row, stride_q_head, stride_k_block, stride_k_token, stride_k_head,
    stride_v_block, stride_v_token, stride_v_head, stride_indices_row, stride_table_req,
    stride_out_row, stride_out_head, num_cache_blocks, num_requests,
    TOPK: gl.constexpr, PAGE_SIZE: gl.constexpr, PAGE_TABLE_WIDTH: gl.constexpr,
    GROUP_SIZE: gl.constexpr, BLOCK_H: gl.constexpr, HEAD_DIM: gl.constexpr, TN: gl.constexpr,
):
    WORDS: gl.constexpr = HEAD_DIM // 2
    BN: gl.constexpr = TN * 16
    LQK: gl.constexpr = gl.BlockedLayout([BLOCK_H, TN, 1, 4], [1, 16, 4, 1], [1, 1, 1, 1], [3, 2, 1, 0])
    LS3: gl.constexpr = gl.SliceLayout(3, LQK)
    LQ3: gl.constexpr = gl.SliceLayout(1, LQK)
    LK3: gl.constexpr = gl.SliceLayout(0, LQK)
    LQE: gl.constexpr = gl.SliceLayout(1, LS3)
    LKE: gl.constexpr = gl.SliceLayout(0, LS3)
    LS: gl.constexpr = gl.SliceLayout(2, LS3)
    LK_TOKENS: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, LK3))
    LS_TOKENS: gl.constexpr = gl.SliceLayout(0, LS)
    LS_HEADS: gl.constexpr = gl.SliceLayout(1, LS)
    LO: gl.constexpr = gl.BlockedLayout([BLOCK_H, 2], [1, 64], [1, 1], [1, 0])
    LO_HEADS: gl.constexpr = gl.SliceLayout(1, LO)
    LO_WORDS: gl.constexpr = gl.SliceLayout(0, LO)
    LP: gl.constexpr = gl.BlockedLayout([1, BLOCK_H], [64, 1], [1, 1], [1, 0])
    LE: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [1, 1], [1, 0])
    LV: gl.constexpr = gl.BlockedLayout([2], [64], [1], [0])
    SMEM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    SMEM2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    row = gl.program_id(0)
    kv_head = gl.program_id(1)
    request = gl.load(token_to_req_ptr + row)
    live = (request >= 0) & (request < num_requests)
    request = gl.minimum(gl.maximum(request, 0), num_requests - 1)
    first_head = kv_head * GROUP_SIZE

    q_words = q_ptr.to(gl.pointer_type(gl.int32))
    heads_q = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, gl.SliceLayout(2, LQ3)))
    word_q = gl.arange(0, WORDS // 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LQ3)))
    lane_q = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LQ3)))
    q_off = (gl.expand_dims(gl.expand_dims((row * stride_q_row + (first_head + heads_q) * stride_q_head) // 2, 1)
                            + gl.expand_dims(word_q * 4, 0), 2)
             + gl.expand_dims(gl.expand_dims(lane_q, 0), 0))
    q_all = gl.load(q_words + q_off, mask=gl.expand_dims(gl.expand_dims(heads_q < GROUP_SIZE, 1), 2), other=0)
    q_smem = gl.allocate_shared_memory(gl.int32, [BLOCK_H, WORDS // 4, 4], SMEM, q_all)
    p_smem = gl.allocate_shared_memory(gl.int32, [BN // 2, BLOCK_H], SMEM2)
    e_smem = gl.allocate_shared_memory(gl.int64, [BN // 2, 2], SMEM2)

    k_words = k_ptr.to(gl.pointer_type(gl.int32)) + kv_head * (stride_k_head // 2)
    v_words = v_ptr.to(gl.pointer_type(gl.int32)) + kv_head * (stride_v_head // 2)
    lane_dk = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LK3)))
    vec_k = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LK3)))
    k_inner = gl.expand_dims(gl.expand_dims(lane_dk * 4, 0), 2) + gl.expand_dims(gl.expand_dims(vec_k, 0), 0)
    word_v = gl.arange(0, WORDS, layout=LV)
    two = gl.arange(0, 2, layout=gl.SliceLayout(0, LE))
    scale_log2: gl.constexpr = (HEAD_DIM ** -0.5) * 1.4426950408889634

    max_value = gl.full((BLOCK_H,), NEG_INF, gl.float32, LS_HEADS)
    normalizer = gl.zeros((BLOCK_H,), gl.float32, LS_HEADS)
    acc_lo = gl.zeros((BLOCK_H, WORDS), gl.float32, LO)
    acc_hi = gl.zeros((BLOCK_H, WORDS), gl.float32, LO)

    for start in range(0, TOPK, BN):
        page_k, slot_k, _ = _token_rows(indices_ptr, table_ptr, row, request, live, stride_indices_row,
                                              stride_table_req, num_cache_blocks, start, LK_TOKENS, BN, TOPK,
                                              PAGE_SIZE, PAGE_TABLE_WIDTH)
        k_rows = k_words + (page_k * (stride_k_block // 2) + slot_k * (stride_k_token // 2))
        k_base = gl.expand_dims(gl.expand_dims(k_rows, 1), 2) + k_inner
        scores3 = gl.zeros((BLOCK_H, BN, 4), gl.float32, LS3)
        for w in gl.static_range(0, WORDS // 4, 4):
            ks = _split4(gl.load(k_base + w * 4), LKE)
            qs = _split4(q_smem.slice(w, 4, dim=1).load(LQ3), LQE)
            for j in gl.static_range(4):
                scores3 = _dot2(gl.expand_dims(qs[j], 1), gl.expand_dims(ks[j], 0), scores3)
        scores = gl.sum(scores3, axis=2) * scale_log2

        page_s, slot_s, valid_s = _token_rows(indices_ptr, table_ptr, row, request, live, stride_indices_row,
                                              stride_table_req, num_cache_blocks, start, LS_TOKENS, BN, TOPK,
                                              PAGE_SIZE, PAGE_TABLE_WIDTH)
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
        v_rows = gl.where(valid_s, page_s * (stride_v_block // 2) + slot_s * (stride_v_token // 2), -1)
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
            v_even = gl.load(v_words + off_even, mask=(row_even >= 0) & (word_v >= 0), other=0)
            v_odd = gl.load(v_words + off_odd, mask=(row_odd >= 0) & (word_v >= 0), other=0)
            lo = gl.expand_dims(gl.convert_layout(_low_halves(v_even, v_odd), LO_WORDS), 0)
            hi = gl.expand_dims(gl.convert_layout(_high_halves(v_even, v_odd), LO_WORDS), 0)
            acc_lo = _dot2(p, lo, acc_lo)
            acc_hi = _dot2(p, hi, acc_hi)

    norm = gl.expand_dims(gl.convert_layout(normalizer, LO_HEADS), 1)
    has_values = norm > 0
    out_lo = gl.where(has_values, acc_lo / gl.maximum(norm, 1.0e-20), 0.0)
    out_hi = gl.where(has_values, acc_hi / gl.maximum(norm, 1.0e-20), 0.0)
    heads_o = gl.arange(0, BLOCK_H, layout=LO_HEADS)
    words_o = gl.arange(0, WORDS, layout=LO_WORDS)
    out_base = (out_ptr + row * stride_out_row + gl.expand_dims((first_head + heads_o) * stride_out_head, 1)
                + gl.expand_dims(words_o * 2, 0))
    head_mask = gl.expand_dims(heads_o < GROUP_SIZE, 1) & gl.expand_dims(words_o >= 0, 0)
    gl.store(out_base, out_lo.to(out_ptr.dtype.element_ty), mask=head_mask)
    gl.store(out_base + 1, out_hi.to(out_ptr.dtype.element_ty), mask=head_mask)


@gluon.jit
def _qsa_mqa_scores_kernel(
    q_ptr, k_ptr, table_ptr, token_to_req_ptr, positions_ptr, sequence_lengths_ptr, visible_ptr, logits_ptr,
    stride_q_row, stride_q_head, stride_k_block, stride_k_token, stride_table_req, stride_logits_row,
    num_rows, num_columns, num_pages, num_requests, score_divisor,
    PAGE_SIZE: gl.constexpr, PAGE_TABLE_WIDTH: gl.constexpr, NUM_HEADS: gl.constexpr, HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr, COMPRESS_RATIO: gl.constexpr, SPLITS: gl.constexpr, TN: gl.constexpr,
):
    BQ: gl.constexpr = ROWS * NUM_HEADS
    WORDS: gl.constexpr = HEAD_DIM // 2
    BN: gl.constexpr = TN * 16
    LQK: gl.constexpr = gl.BlockedLayout([BQ, TN, 1, 4], [1, 16, 4, 1], [1, 1, 1, 1], [3, 2, 1, 0])
    LS3: gl.constexpr = gl.SliceLayout(3, LQK)
    LQ3: gl.constexpr = gl.SliceLayout(1, LQK)
    LK3: gl.constexpr = gl.SliceLayout(0, LQK)
    LQE: gl.constexpr = gl.SliceLayout(1, LS3)
    LKE: gl.constexpr = gl.SliceLayout(0, LS3)
    LS: gl.constexpr = gl.SliceLayout(2, LS3)
    LK_COLUMNS: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, LK3))
    L4: gl.constexpr = gl.BlockedLayout([ROWS, NUM_HEADS, TN], [1, 1, 64], [1, 1, 1], [2, 1, 0])
    LR: gl.constexpr = gl.SliceLayout(1, L4)
    LR_ROWS: gl.constexpr = gl.SliceLayout(1, LR)
    LR_COLUMNS: gl.constexpr = gl.SliceLayout(0, LR)
    SMEM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])

    first_row = gl.program_id(0) * ROWS
    split = gl.program_id(1)
    rows = first_row + gl.arange(0, ROWS, layout=LR_ROWS)
    in_range = rows < num_rows
    requests = gl.load(token_to_req_ptr + rows, mask=in_range, other=-1)
    live = in_range & (requests >= 0) & (requests < num_requests)
    safe_requests = gl.minimum(gl.maximum(requests, 0), num_requests - 1)
    positions = gl.load(positions_ptr + rows, mask=in_range, other=0)
    lengths = gl.load(sequence_lengths_ptr + safe_requests, mask=live, other=0)
    visible = gl.minimum((positions + 1) // COMPRESS_RATIO, lengths // COMPRESS_RATIO)
    if split == 0:
        gl.store(visible_ptr + rows, visible, mask=in_range)
    limits = gl.where(live, gl.minimum(gl.minimum(visible, num_columns), PAGE_TABLE_WIDTH * PAGE_SIZE), 0)
    uniform = gl.min(gl.where(in_range, safe_requests, num_requests), axis=0) == gl.max(
        gl.where(in_range, safe_requests, -1), axis=0)
    passes = gl.where(uniform, 1, ROWS)

    q_words = q_ptr.to(gl.pointer_type(gl.int32))
    vec_q = gl.arange(0, BQ, layout=gl.SliceLayout(1, gl.SliceLayout(2, LQ3)))
    quad_q = gl.arange(0, WORDS // 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LQ3)))
    lane_q = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LQ3)))
    q_rows = first_row + vec_q // NUM_HEADS
    q_off = (gl.expand_dims(gl.expand_dims((q_rows * stride_q_row + (vec_q % NUM_HEADS) * stride_q_head) // 2, 1)
                            + gl.expand_dims(quad_q * 4, 0), 2)
             + gl.expand_dims(gl.expand_dims(lane_q, 0), 0))
    q_all = gl.load(q_words + q_off, mask=gl.expand_dims(gl.expand_dims(q_rows < num_rows, 1), 2), other=0)
    q_smem = gl.allocate_shared_memory(gl.int32, [BQ, WORDS // 4, 4], SMEM, q_all)

    k_words = k_ptr.to(gl.pointer_type(gl.int32))
    lane_dk = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LK3)))
    vec_k = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, LK3)))
    k_inner = gl.expand_dims(gl.expand_dims(lane_dk * 4, 0), 2) + gl.expand_dims(gl.expand_dims(vec_k, 0), 0)
    row_ids = gl.arange(0, ROWS, layout=LR_ROWS)

    for p in range(passes):
        active = uniform | (row_ids == p)
        pass_limits = gl.where(active, limits, 0)
        limit = gl.max(pass_limits, axis=0)
        owner = gl.where(uniform, 0, p)
        request = gl.sum(gl.where(row_ids == owner, safe_requests, 0), axis=0)
        for start in range(split * BN, limit, SPLITS * BN):
            columns_k = start + gl.arange(0, BN, layout=LK_COLUMNS)
            page_k = gl.load(table_ptr + request * stride_table_req + gl.minimum(columns_k // PAGE_SIZE,
                                                                                  PAGE_TABLE_WIDTH - 1))
            page_k = gl.where((page_k >= 0) & (page_k < num_pages), page_k, 0).to(gl.int64)
            k_rows = k_words + (page_k * (stride_k_block // 2) + (columns_k % PAGE_SIZE) * (stride_k_token // 2))
            k_base = gl.expand_dims(gl.expand_dims(k_rows, 1), 2) + k_inner
            scores3 = gl.zeros((BQ, BN, 4), gl.float32, LS3)
            for w in gl.static_range(0, WORDS // 4, 4):
                ks = _split4(gl.load(k_base + w * 4), LKE)
                qs = _split4(q_smem.slice(w, 4, dim=1).load(LQ3), LQE)
                for j in gl.static_range(4):
                    scores3 = _dot2(gl.expand_dims(qs[j], 1), gl.expand_dims(ks[j], 0), scores3)
            relu = gl.maximum(gl.sum(scores3, axis=2), 0.0)
            score = gl.sum(gl.convert_layout(gl.reshape(relu, [ROWS, NUM_HEADS, BN]), L4), axis=1) / score_divisor
            columns = start + gl.arange(0, BN, layout=LR_COLUMNS)
            page = gl.load(table_ptr + request * stride_table_req + gl.minimum(columns // PAGE_SIZE,
                                                                                PAGE_TABLE_WIDTH - 1))
            page_valid = gl.expand_dims((page >= 0) & (page < num_pages), 0)
            keep = gl.expand_dims(columns, 0) < gl.expand_dims(pass_limits, 1)
            gl.store(logits_ptr + gl.expand_dims(rows * stride_logits_row, 1) + gl.expand_dims(columns, 0),
                     gl.where(page_valid, score, float("-inf")), mask=keep)


SPARSE_MIN_PROGRAMS = 64
SPARSE_TOKENS_PER_LANE = 2
MQA_ROWS_PER_PROGRAM = 2
MQA_TOKENS_PER_LANE = 4


def _even_strides(t: torch.Tensor, dims: int) -> bool:
    return all(st % 2 == 0 for st in t.stride()[:dims]) and t.stride(-1) == 1 and t.data_ptr() % 4 == 0


def sparse_applies(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> bool:
    return (q.dtype == k_cache.dtype == v_cache.dtype == torch.float16 and q.shape[2] == 256
            and q.shape[1] // k_cache.shape[2] <= 8 and q.shape[0] * k_cache.shape[2] > SPARSE_MIN_PROGRAMS
            and _even_strides(q, 2) and _even_strides(k_cache, 3) and _even_strides(v_cache, 3))


def sparse_prefill_attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
                             tn=SPARSE_TOKENS_PER_LANE):
    logger.info_once("gfx906 fast path: QSA sparse attention at prefill")
    group = q.shape[1] // k_cache.shape[2]
    _qsa_sparse_prefill_kernel[(q.shape[0], k_cache.shape[2])](
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), logical_indices.stride(0), block_table.stride(0),
        out.stride(0), out.stride(1), k_cache.shape[0], block_table.shape[0],
        TOPK=logical_indices.shape[1], PAGE_SIZE=k_cache.shape[1], PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group, BLOCK_H=triton.next_power_of_2(group), HEAD_DIM=q.shape[2], TN=tn,
        num_warps=1,
    )
    return out


def mqa_applies(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    heads = q.shape[1]
    return (q.dtype == k_cache.dtype == torch.float16 and q.shape[2] % 32 == 0 and heads & (heads - 1) == 0
            and heads * MQA_ROWS_PER_PROGRAM <= 8 and _even_strides(q, 2) and _even_strides(k_cache, 3))


def mqa_scores(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio,
               logits, visible_blocks, score_divisor, rows_per_program=MQA_ROWS_PER_PROGRAM,
               tn=MQA_TOKENS_PER_LANE, splits=None):
    logger.info_once("gfx906 fast path: QSA indexer scores")
    programs = triton.cdiv(q.shape[0], rows_per_program)
    splits = splits or max(8, min(64, 4096 // programs))
    _qsa_mqa_scores_kernel[(programs, splits)](
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, visible_blocks, logits,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), page_table.stride(0), logits.stride(0),
        q.shape[0], logits.shape[1], k_cache.shape[0], page_table.shape[0], float(score_divisor),
        PAGE_SIZE=k_cache.shape[1], PAGE_TABLE_WIDTH=page_table.shape[1], NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2], ROWS=rows_per_program, COMPRESS_RATIO=compress_ratio, SPLITS=splits, TN=tn,
        num_warps=1,
    )
    return logits, visible_blocks
