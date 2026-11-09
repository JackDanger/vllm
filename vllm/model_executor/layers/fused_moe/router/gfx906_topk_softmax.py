"""Softmax top-k MoE routing for decode on gfx906.

vLLM's C++ `topkGating` takes ~18 us per call at 512 experts on gfx906 for one or two tokens. One
Triton program per token does the softmax and an iterated argmax in registers in a few microseconds.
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
