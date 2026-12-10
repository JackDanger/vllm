"""Top-k MoE routing on gfx906: softmax (decode), and sigmoid with a selection bias.

vLLM's C++ `topkGating` takes ~18 us per call at 512 experts on gfx906 for one or two tokens. One
Triton program per token does the scoring and an iterated argmax in registers in a few microseconds.
The sigmoid variant replaces the torch grouped top-k for one expert group (HYV4), which spends
about eight launches per MoE layer on sigmoid, bias, three topk passes, a gather and the scaling.
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_TOKENS = 16


@triton.jit
def _topk_softmax_kernel(logits_ptr, weights_ptr, ids_ptr, source_rows_ptr, num_rows, stride_row,
                         NUM_EXPERTS: tl.constexpr, TOP_K: tl.constexpr, RENORMALIZE: tl.constexpr,
                         BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    experts = tl.arange(0, BLOCK_E)
    valid = experts < NUM_EXPERTS
    logits = tl.load(logits_ptr + row * stride_row + experts, mask=valid, other=-float("inf")).to(tl.float32)
    probs = tl.exp(logits - tl.max(logits, axis=0))
    probs = probs / tl.sum(probs, axis=0)
    remaining = tl.where(valid, probs, -1.0)
    slots = tl.arange(0, BLOCK_K)
    picked_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
    picked_weights = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.argmax(remaining, axis=0)
        weight = tl.max(remaining, axis=0)
        picked_ids = tl.where(slots == k, best, picked_ids)
        picked_weights = tl.where(slots == k, weight, picked_weights)
        remaining = tl.where(experts == best, -1.0, remaining)
    if RENORMALIZE:
        picked_weights = picked_weights / tl.sum(picked_weights, axis=0)
    keep = slots < TOP_K
    tl.store(ids_ptr + row * TOP_K + slots, picked_ids, mask=keep)
    tl.store(weights_ptr + row * TOP_K + slots, picked_weights, mask=keep)
    tl.store(source_rows_ptr + row * TOP_K + slots, slots * num_rows + row, mask=keep)


def topk_softmax_applies(gating_output: torch.Tensor, topk: int) -> bool:
    return (gating_output.dim() == 2 and gating_output.size(0) <= MAX_TOKENS
            and gating_output.stride(1) == 1 and topk <= gating_output.size(1))


def topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize):
    logger.info_once("gfx906 fast path: Triton softmax top-k routing for up to %d tokens", MAX_TOKENS)
    rows, experts = gating_output.shape
    _topk_softmax_kernel[(rows,)](
        gating_output, topk_weights, topk_ids, token_expert_indices, rows, gating_output.stride(0),
        NUM_EXPERTS=experts, TOP_K=topk_ids.size(1), RENORMALIZE=renormalize,
        BLOCK_E=triton.next_power_of_2(experts), BLOCK_K=triton.next_power_of_2(topk_ids.size(1)),
        num_warps=1,
    )
    return topk_weights, topk_ids


@triton.jit
def _topk_sigmoid_bias_kernel(logits_ptr, bias_ptr, weights_ptr, ids_ptr, stride_row, scale,
                              NUM_EXPERTS: tl.constexpr, TOP_K: tl.constexpr, RENORMALIZE: tl.constexpr,
                              BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, BLOCK_E)
    valid = experts < NUM_EXPERTS
    logits = tl.load(logits_ptr + row * stride_row + experts, mask=valid, other=0.0).to(tl.float32)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    biased = scores + tl.load(bias_ptr + experts, mask=valid, other=0.0).to(tl.float32)
    bits = biased.to(tl.int32, bitcast=True)
    order = (bits ^ ((bits >> 31) | -2147483648)).to(tl.uint32, bitcast=True).to(tl.int64)
    keys = tl.where(valid, (order << 31) | (0x7FFFFFFF - experts).to(tl.int64), -1)
    keys = tl.sort(keys, descending=True)
    slots = tl.arange(0, BLOCK_E)
    picked = (0x7FFFFFFF - (keys & 0x7FFFFFFF)).to(tl.int32)
    keep = slots < TOP_K
    picked_logits = tl.load(logits_ptr + row * stride_row + picked, mask=keep, other=0.0).to(tl.float32)
    weights = tl.where(keep, 1.0 / (1.0 + tl.exp(-picked_logits)), 0.0)
    if RENORMALIZE:
        weights = weights / tl.sum(weights, axis=0)
    tl.store(ids_ptr + row * TOP_K + slots, picked, mask=keep)
    tl.store(weights_ptr + row * TOP_K + slots, weights * scale, mask=keep)


@triton.jit
def _router_gemv_kernel(x_ptr, w_ptr, out_ptr, rows, K, stride_x, stride_w, stride_out,
                        ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    outputs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((ROWS, BLOCK_N), tl.float32)
    tokens = tl.arange(0, ROWS)
    for k0 in range(0, K, BLOCK_K):
        depth = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + outputs[:, None].to(tl.int64) * stride_w + depth[None, :])
        for t in tl.static_range(ROWS):
            x = tl.load(x_ptr + t * stride_x + depth, mask=(depth < K) & (t < rows), other=0.0).to(tl.float32)
            part = tl.sum(w * x[None, :], axis=1)
            acc += tl.where(tokens[:, None] == t, part[None, :], 0.0)
    tl.store(out_ptr + tokens[:, None] * stride_out + outputs[None, :], acc, mask=tokens[:, None] < rows)


ROUTER_GEMV_MAX_ROWS = 16
ROUTER_ROCBLAS_MIN_ROWS = 512


def router_gemv_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (x.dim() == 2 and x.size(0) < ROUTER_ROCBLAS_MIN_ROWS and x.dtype == torch.float16
            and weight.dtype == torch.float32 and weight.is_contiguous() and x.stride(1) == 1
            and weight.size(1) % 1024 == 0)


def router_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """fp32 router logits `x @ weight.T` for a few fp16 rows, each fp32 weight block read once
    for every row; rocBLAS's fp32 GEMM takes ~30 us for 512 x 3072 at one row on gfx906."""
    logger.info_once("gfx906 fast path: Triton fp32 router GEMV for up to %d rows", ROUTER_GEMV_MAX_ROWS)
    rows, k = x.shape
    out = torch.empty((rows, weight.size(0)), dtype=torch.float32, device=x.device)
    if rows == 0:
        return out
    for begin in range(0, rows, ROUTER_GEMV_MAX_ROWS):
        part = min(ROUTER_GEMV_MAX_ROWS, rows - begin)
        _router_gemv_kernel[(weight.size(0),)](
            x[begin:], weight, out[begin:], part, k, x.stride(0), weight.stride(0), out.stride(0),
            ROWS=triton.next_power_of_2(part), BLOCK_N=1, BLOCK_K=1024, num_warps=2 if part == 1 else 1,
        )
    return out


def topk_sigmoid_bias(gating_output, bias, topk, renormalize, routed_scaling_factor):
    """(weights fp32, ids int32) `[T, topk]`: experts chosen by sigmoid(logits) + bias, weighted by
    the unbiased sigmoid, renormalized if asked, times `routed_scaling_factor`; torch's grouped
    top-k with one group, which picks the same experts up to ties, in score order."""
    logger.info_once("gfx906 fast path: Triton sigmoid top-k routing with selection bias")
    rows, experts = gating_output.shape
    weights = torch.empty((rows, topk), dtype=torch.float32, device=gating_output.device)
    ids = torch.empty((rows, topk), dtype=torch.int32, device=gating_output.device)
    if rows == 0:
        return weights, ids
    _topk_sigmoid_bias_kernel[(rows,)](
        gating_output, bias, weights, ids, gating_output.stride(0), float(routed_scaling_factor),
        NUM_EXPERTS=experts, TOP_K=topk, RENORMALIZE=renormalize,
        BLOCK_E=triton.next_power_of_2(experts), BLOCK_K=triton.next_power_of_2(topk), num_warps=4,
    )
    return weights, ids
