# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.models.mistral_large5.gfx906.bf16_gemv import bf16_linear
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

CACHE_ROW = 512
UNIFORM_MAX_QUERY_LEN = 8
SCORE_ELEMENTS = 1 << 24
SCORE_BLOCK = 256
SELECT_BLOCK = 2048
PREFILL_BLOCK_T = 32
CACHE_BLOCK_WARM = 256
PREFILL_BLOCK_S = 64
ATTENTION_BLOCK_N = 32
ATTENTION_CHUNK_D = 64
DECODE_SPLITS = 8
HEAD_TILE = 16


@dataclass
class NanoCacheMetadata:

    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    token_position: torch.Tensor
    num_actual_tokens: int
    num_reqs: int
    block_size: int
    uniform_query_len: int | None
    query_start_loc_cpu: list[int] | None
    seq_lens_cpu: list[int] | None
    host_token_request: torch.Tensor | None

    def token_request(self) -> torch.Tensor:
        if self.uniform_query_len is None:
            return self.host_token_request
        return (
            torch.arange(self.num_actual_tokens, device=self.slot_mapping.device, dtype=torch.int32)
            // self.uniform_query_len
        )


class NanoCacheMetadataBuilder(AttentionMetadataBuilder[NanoCacheMetadata]):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.cache_block_size = kv_cache_spec.block_size

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> NanoCacheMetadata:
        cm = common_attn_metadata
        num_reqs, num_tokens = cm.num_reqs, cm.num_actual_tokens
        uniform = (
            cm.max_query_len <= UNIFORM_MAX_QUERY_LEN
            and cm.max_query_len * num_reqs == num_tokens
            and cm.positions is not None
        )
        common = dict(
            slot_mapping=cm.slot_mapping[:num_tokens],
            block_table=cm.block_table_tensor[:num_reqs],
            num_actual_tokens=num_tokens,
            num_reqs=num_reqs,
            block_size=self.kernel_block_size or self.cache_block_size,
        )
        if uniform:
            return NanoCacheMetadata(
                **common,
                token_position=cm.positions[:num_tokens],
                uniform_query_len=cm.max_query_len,
                query_start_loc_cpu=None,
                seq_lens_cpu=None,
                host_token_request=None,
            )
        starts = cm.query_start_loc_cpu[: num_reqs + 1].tolist()
        lengths = cm.seq_lens.cpu()[:num_reqs].tolist()
        query_lens = torch.tensor([starts[r + 1] - starts[r] for r in range(num_reqs)], dtype=torch.int64)
        request = torch.repeat_interleave(torch.arange(num_reqs, dtype=torch.int32), query_lens)
        first = torch.tensor(starts[:-1], dtype=torch.int64)
        context = torch.tensor(lengths, dtype=torch.int64) - query_lens
        position = context[request.long()] + torch.arange(num_tokens) - first[request.long()]
        return NanoCacheMetadata(
            **common,
            token_position=position.to(self.device, non_blocking=True),
            uniform_query_len=None,
            query_start_loc_cpu=starts,
            seq_lens_cpu=lengths,
            host_token_request=request.to(self.device, non_blocking=True),
        )


class NanoCacheBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_name() -> str:
        return "MISTRAL_LARGE5_GFX906_CACHE"

    @staticmethod
    def get_builder_cls():
        return NanoCacheMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [CACHE_ROW]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False


class NanoCache(DeepseekV32IndexerCache):
    def __init__(self, prefix: str, cache_config):
        super().__init__(
            head_dim=CACHE_ROW,
            dtype=torch.float16,
            prefix=prefix,
            cache_config=cache_config,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return NanoCacheBackend

    def metadata(self) -> NanoCacheMetadata | None:
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return None
        meta = metadata.get(self.prefix)
        if meta is None or meta.num_actual_tokens == 0:
            return None
        if meta.block_size != self.kv_cache.shape[1]:
            raise ValueError(
                f"{self.prefix}: block table counts {meta.block_size}-token blocks, "
                f"the cache holds {self.kv_cache.shape[1]}"
            )
        return meta


@triton.jit
def _write_rows_kernel(
    kv_ptr, index_ptr, slots_ptr, kv_cache_ptr, index_cache_ptr, kv_stride, index_stride,
    KV_WIDTH: tl.constexpr, INDEX_WIDTH: tl.constexpr, ROW: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot < 0:
        return
    kv_columns = tl.arange(0, KV_WIDTH)
    kv = tl.load(kv_ptr + token * kv_stride + kv_columns)
    tl.store(kv_cache_ptr + slot * ROW + kv_columns, kv.to(tl.float16))
    index_columns = tl.arange(0, INDEX_WIDTH)
    key = tl.load(index_ptr + token * index_stride + index_columns)
    tl.store(index_cache_ptr + slot * ROW + index_columns, key.to(tl.float16))


def write_rows(
    kv: torch.Tensor,
    index_keys: torch.Tensor,
    slots: torch.Tensor,
    kv_cache: torch.Tensor,
    index_cache: torch.Tensor,
) -> None:
    tokens = slots.shape[0]
    if tokens == 0:
        return
    assert kv.stride(-1) == 1 and index_keys.stride(-1) == 1
    _write_rows_kernel[(tokens,)](
        kv, index_keys, slots, kv_cache, index_cache, kv.stride(0), index_keys.stride(0),
        KV_WIDTH=kv.shape[1], INDEX_WIDTH=index_keys.shape[1], ROW=CACHE_ROW, num_warps=2,
    )


@triton.jit(do_not_specialize=['first_row', 'scores_stride'])
def _index_scores_kernel(
    query_ptr, weights_ptr, cache_ptr, block_table_ptr, requests_ptr, positions_ptr, slots_ptr, scores_ptr,
    first_row, block_table_stride, block_size, scores_stride, topk,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROW: tl.constexpr, BLOCK_S: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    keys = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    row = first_row + token
    slot = tl.load(slots_ptr + row)
    causal = tl.where(slot >= 0, tl.load(positions_ptr + row).to(tl.int64) + 1, 0)
    if (causal > topk) & (tl.program_id(1) * BLOCK_S < causal):
        live = keys < causal
        request = tl.load(requests_ptr + row).to(tl.int64)
        blocks = tl.load(
            block_table_ptr + request * block_table_stride + keys // block_size, mask=live, other=0
        ).to(tl.int64)
        key_slots = blocks * block_size + keys % block_size
        dims = tl.arange(0, DIM)
        key_rows = tl.load(
            cache_ptr + key_slots[:, None] * ROW + dims[None, :], mask=live[:, None], other=0.0
        ).to(tl.float32)
        total = tl.zeros((BLOCK_S,), tl.float32)
        for head in tl.static_range(HEADS):
            query = tl.load(query_ptr + row * HEADS * DIM + head * DIM + dims)
            weight = tl.load(weights_ptr + row * HEADS + head)
            total += tl.maximum(tl.sum(key_rows * query[None, :], axis=1), 0.0) * weight
        tl.store(scores_ptr + token * scores_stride + keys, total, mask=live)


@triton.jit(do_not_specialize=['first_row', 'rows', 'request', 'scores_stride', 'first_position'])
def _prefill_index_scores_kernel(
    query_ptr, weights_ptr, cache_ptr, block_table_ptr, positions_ptr, scores_ptr,
    first_row, rows, request, block_table_stride, block_size, scores_stride, first_position, topk,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROW: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_S: tl.constexpr,
):
    tile = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    keys = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    inside = tile < rows
    row = first_row + tile
    causal = tl.load(positions_ptr + row, mask=inside, other=-1).to(tl.int64) + 1
    last_causal = first_position + tl.minimum(rows, (tl.program_id(0) + 1) * BLOCK_T)
    if (tl.program_id(1) * BLOCK_S < last_causal) & (last_causal > topk):
        live_keys = keys < last_causal
        blocks = tl.load(
            block_table_ptr + request * block_table_stride + keys // block_size, mask=live_keys, other=0
        ).to(tl.int64)
        dims = tl.arange(0, DIM)
        key_rows = tl.load(
            cache_ptr + (blocks * block_size + keys % block_size)[:, None] * ROW + dims[None, :],
            mask=live_keys[:, None], other=0.0,
        ).to(tl.float32)
        total = tl.zeros((BLOCK_T, BLOCK_S), tl.float32)
        for head in tl.static_range(HEADS):
            query = tl.load(
                query_ptr + row[:, None] * HEADS * DIM + head * DIM + dims[None, :], mask=inside[:, None], other=0.0
            )
            weight = tl.load(weights_ptr + row * HEADS + head, mask=inside, other=0.0)
            score = tl.dot(query, tl.trans(key_rows), input_precision="ieee")
            total += tl.maximum(score, 0.0) * weight[:, None]
        live = inside[:, None] & (keys[None, :] < causal[:, None])
        tl.store(scores_ptr + tile[:, None] * scores_stride + keys[None, :], total, mask=live)


def prefill_index_scores(
    query, weights, index_cache, block_table, positions, first_row, rows, request, first_position, width, topk,
):
    scores = torch.empty((rows, width), dtype=torch.float32, device=query.device)
    if rows == 0 or width <= topk:
        return scores
    _prefill_index_scores_kernel[(triton.cdiv(rows, PREFILL_BLOCK_T), triton.cdiv(width, PREFILL_BLOCK_S))](
        query, weights, index_cache, block_table, positions, scores, first_row, rows, request,
        block_table.stride(0), index_cache.shape[1], scores.stride(0), first_position, topk,
        HEADS=query.shape[1], DIM=query.shape[2], ROW=CACHE_ROW, BLOCK_T=PREFILL_BLOCK_T,
        BLOCK_S=PREFILL_BLOCK_S, num_warps=4,
    )
    return scores


@triton.jit
def _ordered_key(scores):
    bits = scores.to(tl.int32, bitcast=True)
    return (bits ^ ((bits >> 31) | -2147483648)).to(tl.uint32, bitcast=True)


@triton.jit(do_not_specialize=['first_row', 'scores_stride'])
def _select_kernel(
    scores_ptr, positions_ptr, slots_ptr, picks_ptr, counts_ptr, first_row, scores_stride, picks_stride,
    TOPK: tl.constexpr, BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = first_row + token
    slot = tl.load(slots_ptr + row)
    causal = tl.where(slot >= 0, tl.load(positions_ptr + row).to(tl.int64) + 1, 0)
    offsets = tl.arange(0, BLOCK)
    if causal <= TOPK:
        for fill in range(0, TOPK, BLOCK):
            tl.store(picks_ptr + token * picks_stride + fill + offsets, (fill + offsets).to(tl.int32))
        tl.store(counts_ptr + token, causal.to(tl.int32))
    else:
        digits = tl.arange(0, 256)
        prefix = tl.zeros((), tl.uint32)
        prefix_mask = tl.zeros((), tl.uint32)
        need = tl.full((), TOPK, tl.int32)
        for byte in tl.static_range(4):
            histogram = tl.zeros((256,), tl.int32)
            for start in range(0, causal, BLOCK):
                live = start + offsets < causal
                key = _ordered_key(
                    tl.load(scores_ptr + token * scores_stride + start + offsets, mask=live, other=0.0)
                )
                match = live & ((key & prefix_mask) == prefix)
                histogram += tl.histogram(((key >> (24 - 8 * byte)) & 255).to(tl.int32), 256, mask=match)
            at_or_above = tl.sum(histogram, axis=0) - tl.cumsum(histogram, axis=0) + histogram
            digit = tl.max(tl.where(at_or_above >= need, digits, -1), axis=0)
            need -= tl.sum(tl.where(digits > digit, histogram, 0), axis=0)
            prefix = prefix | (digit.to(tl.uint32) << (24 - 8 * byte))
            prefix_mask = prefix_mask | (tl.full((), 255, tl.uint32) << (24 - 8 * byte))
        written = tl.zeros((), tl.int32)
        ties = tl.zeros((), tl.int32)
        for start in range(0, causal, BLOCK):
            live = start + offsets < causal
            key = _ordered_key(tl.load(scores_ptr + token * scores_stride + start + offsets, mask=live, other=0.0))
            tie = live & (key == prefix)
            keep = (live & (key > prefix)) | (tie & (ties + tl.cumsum(tie.to(tl.int32), axis=0) <= need))
            rank = written + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            tl.store(picks_ptr + token * picks_stride + rank, (start + offsets).to(tl.int32), mask=keep)
            written += tl.sum(keep.to(tl.int32), axis=0)
            ties += tl.sum(tie.to(tl.int32), axis=0)
        tl.store(counts_ptr + token, written)


def select_keys(
    scores: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor, first_row: int, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = scores.shape[0]
    picks = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    counts = torch.empty((rows,), dtype=torch.int32, device=scores.device)
    if rows:
        _select_kernel[(rows,)](
            scores, positions, slots, picks, counts, first_row, scores.stride(0), picks.stride(0),
            TOPK=topk, BLOCK=SELECT_BLOCK, num_warps=8,
        )
    return picks, counts


def index_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    first_row: int,
    rows: int,
    width: int,
    topk: int,
) -> torch.Tensor:
    heads, dim = query.shape[1:]
    assert query.is_contiguous() and weights.is_contiguous()
    scores = torch.empty((rows, width), dtype=torch.float32, device=query.device)
    if rows == 0 or width <= topk:
        return scores
    _index_scores_kernel[(rows, triton.cdiv(width, SCORE_BLOCK))](
        query, weights, index_cache, block_table, requests, positions, slots, scores,
        first_row, block_table.stride(0), index_cache.shape[1], scores.stride(0), topk,
        HEADS=heads, DIM=dim, ROW=CACHE_ROW, BLOCK_S=SCORE_BLOCK, num_warps=4,
    )
    return scores


@triton.jit(do_not_specialize=['first_row'])
def _sparse_attention_kernel(
    q_ptr, cache_ptr, picks_ptr, counts_ptr, block_table_ptr, requests_ptr, out_ptr, part_acc_ptr,
    part_ml_ptr, first_row, q_stride, picks_stride, block_table_stride, block_size, out_stride, scale,
    HEADS: tl.constexpr, HEAD_TILE: tl.constexpr, DIM: tl.constexpr, ROW: tl.constexpr, BLOCK_N: tl.constexpr,
    CHUNK_D: tl.constexpr, SPLITS: tl.constexpr, TOPK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    row = first_row + token
    request = tl.load(requests_ptr + row).to(tl.int64)
    count = tl.load(counts_ptr + token)
    heads = tl.arange(0, HEAD_TILE)
    head_mask = heads < HEADS
    values = tl.arange(0, DIM)
    m_i = tl.full((HEAD_TILE,), float("-inf"), tl.float32)
    l_i = tl.zeros((HEAD_TILE,), tl.float32)
    acc = tl.zeros((HEAD_TILE, DIM), tl.float32)
    split_len: tl.constexpr = TOPK // SPLITS
    first = split * split_len
    last = tl.minimum(count, first + split_len)
    columns = tl.arange(0, BLOCK_N)
    for start in range(first, last, BLOCK_N):
        live = start + columns < last
        position = tl.load(picks_ptr + token * picks_stride + start + columns, mask=live, other=0).to(tl.int64)
        block = tl.load(
            block_table_ptr + request * block_table_stride + position // block_size, mask=live, other=0
        ).to(tl.int64)
        key_row = cache_ptr + (block * block_size + position % block_size)[:, None] * ROW
        scores = tl.zeros((HEAD_TILE, BLOCK_N), tl.float32)
        for chunk in tl.static_range(0, DIM, CHUNK_D):
            dims = chunk + tl.arange(0, CHUNK_D)
            q_chunk = tl.load(
                q_ptr + row * q_stride + heads[:, None] * DIM + dims[None, :], mask=head_mask[:, None], other=0.0
            ).to(tl.float32)
            k_chunk = tl.load(key_row + dims[None, :], mask=live[:, None], other=0.0).to(tl.float32)
            scores += tl.dot(q_chunk, tl.trans(k_chunk), input_precision="ieee")
        scores = tl.where(live[None, :], scores * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(live[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(key_row + DIM + values[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        m_i = m_new
    if SPLITS == 1:
        out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
        tl.store(
            out_ptr + row * out_stride + heads[:, None] * DIM + values[None, :], out, mask=head_mask[:, None]
        )
    else:
        part = (token * SPLITS + split) * HEADS + heads
        tl.store(part_acc_ptr + part[:, None] * DIM + values[None, :], acc, mask=head_mask[:, None])
        tl.store(part_ml_ptr + part * 2, m_i, mask=head_mask)
        tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=head_mask)


@triton.jit(do_not_specialize=['first_row'])
def _combine_splits_kernel(
    part_acc_ptr, part_ml_ptr, out_ptr, first_row, out_stride,
    HEADS: tl.constexpr, DIM: tl.constexpr, SPLITS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    part = (token * SPLITS + splits) * HEADS + head
    m = tl.load(part_ml_ptr + part * 2)
    l = tl.load(part_ml_ptr + part * 2 + 1)
    m_all = tl.max(m, axis=0)
    weight = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_all))
    total = tl.sum(l * weight, axis=0)
    values = tl.arange(0, DIM)
    acc = tl.sum(tl.load(part_acc_ptr + part[:, None] * DIM + values[None, :]) * weight[:, None], axis=0)
    out = acc / tl.where(total > 0, total, 1.0)
    tl.store(out_ptr + (first_row + token) * out_stride + head * DIM + values, out)


def sparse_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    picks: torch.Tensor,
    counts: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    out: torch.Tensor,
    first_row: int,
    scale: float,
    splits: int,
) -> None:
    rows, topk = picks.shape
    heads, dim = q.shape[1:]
    if rows == 0:
        return
    assert q.stride(2) == 1 and q.stride(1) == dim and out.is_contiguous() and picks.stride(1) == 1
    assert topk % (splits * ATTENTION_BLOCK_N) == 0
    if splits > 1:
        part_acc = torch.empty((rows * splits * heads, dim), dtype=torch.float32, device=q.device)
        part_ml = torch.empty((rows * splits * heads, 2), dtype=torch.float32, device=q.device)
    else:
        part_acc = part_ml = out
    _sparse_attention_kernel[(rows, splits)](
        q, kv_cache, picks, counts, block_table, requests, out, part_acc, part_ml, first_row,
        q.stride(0), picks.stride(0), block_table.stride(0), kv_cache.shape[1], out.stride(0), scale,
        HEADS=heads, HEAD_TILE=HEAD_TILE, DIM=dim, ROW=CACHE_ROW, BLOCK_N=ATTENTION_BLOCK_N,
        CHUNK_D=ATTENTION_CHUNK_D, SPLITS=splits, TOPK=topk, num_warps=4,
    )
    if splits > 1:
        _combine_splits_kernel[(rows, heads)](
            part_acc, part_ml, out, first_row, out.stride(0), HEADS=heads, DIM=dim, SPLITS=splits, num_warps=4,
        )


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float):
    return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, eps)


def request_rows(cache: torch.Tensor, block_table: torch.Tensor, request: int, length: int) -> torch.Tensor:
    blocks = block_table[request, : -(-length // cache.shape[1])].long()
    return cache[blocks].reshape(-1, cache.shape[2])[:length]


def dense_sparse_rows(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    positions: torch.Tensor,
    picks: torch.Tensor | None,
    scale: float,
    topk: int,
) -> torch.Tensor:
    allowed = torch.arange(keys.shape[0], device=keys.device)[None, :] <= positions[:, None]
    if picks is not None:
        chosen = torch.zeros_like(allowed)
        chosen.scatter_(1, picks.long().clamp(max=keys.shape[0] - 1), True)
        allowed = torch.where((positions + 1 > topk)[:, None], chosen & allowed, allowed)
    scores = torch.einsum("thd,sd->ths", q.float() * scale, keys)
    scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
    return torch.einsum("ths,sd->thd", scores.softmax(dim=-1), values)


def sparse_mqa_rows(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    positions: torch.Tensor,
    scale: float,
    topk: int,
    index_q: torch.Tensor | None,
    index_w: torch.Tensor | None,
    index_keys: torch.Tensor | None,
) -> torch.Tensor:
    length = keys.shape[0]
    key_positions = torch.arange(length, device=keys.device)
    causal = key_positions[None, :] <= positions[:, None]
    scores = torch.einsum("thd,sd->ths", q.float() * scale, keys)
    allowed = causal
    if index_q is not None and length > topk:
        index_scores = torch.einsum("thd,sd->ths", index_q, index_keys).relu()
        index_scores = torch.einsum("ths,th->ts", index_scores, index_w)
        index_scores = index_scores.masked_fill(~causal, float("-inf"))
        chosen = index_scores.sort(dim=-1, descending=True, stable=True).indices[:, :topk]
        selected = torch.zeros_like(causal)
        selected.scatter_(1, chosen, True)
        sparse_rows = (positions + 1 > topk)[:, None]
        allowed = torch.where(sparse_rows, selected & causal, causal)
    scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
    return torch.einsum("ths,sd->thd", scores.softmax(dim=-1), values)


class MistralSparseMQAAttention(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        total_heads = config.num_attention_heads
        if config.num_key_value_heads != 1 or self.head_dim * 2 != CACHE_ROW:
            raise ValueError("Mistral Large 5 sparse MQA expects one 256-wide kv head")
        self.q_proj = ColumnParallelLinear(
            hidden, total_heads * self.head_dim, bias=False, prefix=f"{prefix}.q_proj"
        )
        self.kv_proj = ReplicatedLinear(
            hidden, 2 * self.head_dim, bias=False, prefix=f"{prefix}.kv_proj"
        )
        self.o_proj = RowParallelLinear(
            total_heads * self.head_dim,
            hidden,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )
        self.local_heads = self.q_proj.output_size_per_partition // self.head_dim
        self.scale = self.head_dim**-0.5
        self.topk = config.index_topk
        self.max_len = vllm_config.model_config.max_model_len
        self.index_heads = config.index_n_heads
        self.index_dim = config.index_head_dim
        self.index_eps = config.indexer_norm_eps
        self.index_weight_scale = self.index_dim**-0.5 * self.index_heads**-0.5
        f32 = dict(dtype=torch.float32)
        self.index_q_norm_weight = nn.Parameter(torch.empty(hidden, **f32), requires_grad=False)
        self.index_q_norm_bias = nn.Parameter(torch.empty(hidden, **f32), requires_grad=False)
        bf16 = dict(dtype=torch.bfloat16)
        self.index_wq_b = nn.Parameter(
            torch.empty(self.index_heads * self.index_dim, hidden, **bf16), requires_grad=False
        )
        self.index_wk_weights = nn.Parameter(
            torch.empty(self.index_dim + self.index_heads, hidden, **bf16), requires_grad=False
        )
        self.index_k_norm_weight = nn.Parameter(torch.empty(self.index_dim, **f32), requires_grad=False)
        self.index_k_norm_bias = nn.Parameter(torch.empty(self.index_dim, **f32), requires_grad=False)
        self.mqa_cache = NanoCache(f"{prefix}.kv_cache", vllm_config.cache_config)
        self.index_cache = NanoCache(f"{prefix}.index_cache", vllm_config.cache_config)

    def warm_prefill_kernels(self) -> None:
        device = self.index_q_norm_weight.device
        width, rows = self.topk + 1, PREFILL_BLOCK_T
        blocks = -(-width // CACHE_BLOCK_WARM)
        cache = torch.zeros(blocks, CACHE_BLOCK_WARM, CACHE_ROW, dtype=torch.float16, device=device)
        table = torch.arange(blocks, dtype=torch.int32, device=device).view(1, -1)
        positions = torch.arange(width - rows, width, device=device)
        query = torch.zeros(rows, self.index_heads, self.index_dim, device=device)
        weights = torch.zeros(rows, self.index_heads, device=device)
        scores = prefill_index_scores(query, weights, cache, table, positions, 0, rows, 0, width - rows, width, self.topk)
        select_keys(scores, positions, torch.zeros(rows, dtype=torch.int64, device=device), 0, self.topk)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        kv, _ = self.kv_proj(hidden_states)
        x = hidden_states.float()
        k_weights = bf16_linear(x, self.index_wk_weights)
        index_k, index_w = k_weights.split([self.index_dim, self.index_heads], dim=-1)
        index_k = layer_norm(index_k, self.index_k_norm_weight, self.index_k_norm_bias, self.index_eps)
        index_q = bf16_linear(
            layer_norm(x, self.index_q_norm_weight, self.index_q_norm_bias, self.index_eps),
            self.index_wq_b,
        ).view(-1, self.index_heads, self.index_dim)
        index_w = (index_w * self.index_weight_scale).contiguous()
        out = torch.zeros(
            hidden_states.shape[0], self.local_heads, self.head_dim,
            dtype=torch.float32, device=hidden_states.device,
        )
        meta = self.mqa_cache.metadata()
        if meta is not None:
            self.attend(meta, q, kv, index_q, index_k, index_w, out)
        return out.flatten(1)

    def attend(self, meta, q, kv, index_q, index_k, index_w, out) -> None:
        tokens = meta.num_actual_tokens
        index_meta = self.index_cache.metadata()
        write_rows(kv[:tokens], index_k[:tokens], meta.slot_mapping, self.mqa_cache.kv_cache, self.index_cache.kv_cache)
        q = q[:tokens].view(tokens, self.local_heads, self.head_dim)
        index_q = index_q[:tokens].contiguous()
        if meta.uniform_query_len is not None:
            self.attend_uniform(meta, index_meta, meta.token_request(), q, index_q, index_w, out, tokens)
            return
        starts = meta.query_start_loc_cpu
        for request in range(meta.num_reqs):
            first, last = starts[request], starts[request + 1]
            if first == last:
                continue
            length = meta.seq_lens_cpu[request]
            context = length - (last - first)
            rows = request_rows(self.mqa_cache.kv_cache, meta.block_table, request, length).float()
            keys, values = rows[:, : self.head_dim], rows[:, self.head_dim : CACHE_ROW]
            chunk = max(1, SCORE_ELEMENTS // (self.local_heads * length))
            for lo in range(first, last, chunk):
                hi = min(last, lo + chunk)
                picks = None
                if context + hi - first > self.topk:
                    scores = prefill_index_scores(
                        index_q, index_w, self.index_cache.kv_cache, index_meta.block_table, meta.token_position,
                        lo, hi - lo, request, context + lo - first, context + hi - first, self.topk,
                    )
                    picks, _ = select_keys(scores, meta.token_position, meta.slot_mapping, lo, self.topk)
                positions = meta.token_position[lo:hi]
                out[lo:hi] = dense_sparse_rows(q[lo:hi], keys, values, positions, picks, self.scale, self.topk)

    def attend_uniform(self, meta, index_meta, requests, q, index_q, index_w, out, tokens):
        scores = index_scores(
            index_q, index_w, self.index_cache.kv_cache, index_meta.block_table, requests,
            meta.token_position, meta.slot_mapping, 0, tokens, self.max_len, self.topk,
        )
        self.attend_rows(meta, requests, q, out, scores, 0, tokens, DECODE_SPLITS)

    def attend_rows(self, meta, requests, q, out, scores, first, rows, splits):
        picks, counts = select_keys(scores, meta.token_position, meta.slot_mapping, first, self.topk)
        sparse_attention(
            q, self.mqa_cache.kv_cache, picks, counts, meta.block_table, requests, out, first, self.scale,
            splits,
        )
