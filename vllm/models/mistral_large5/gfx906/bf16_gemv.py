# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.triton_utils import tl, triton

ROWS = 4
BLOCK_N = 4
BLOCK_K = 256
NUM_WARPS = 2


@triton.jit(do_not_specialize=["m"])
def _bf16_gemv_kernel(
    x_ptr, w_ptr, y_ptr, m, n, k, stride_x, stride_w, stride_y,
    ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < n
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < m
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for start in range(0, k, BLOCK_K):
        ks = start + tl.arange(0, BLOCK_K)
        k_mask = ks < k
        bits = tl.load(
            w_ptr + cols.to(tl.int64)[:, None] * stride_w + ks[None, :],
            mask=col_mask[:, None] & k_mask[None, :], other=0,
        )
        w = (bits.to(tl.int32) << 16).to(tl.float32, bitcast=True)
        x = tl.load(
            x_ptr + rows.to(tl.int64)[:, None] * stride_x + ks[None, :], mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    tl.store(
        y_ptr + rows.to(tl.int64)[:, None] * stride_y + cols[None, :], acc,
        mask=row_mask[:, None] & col_mask[None, :],
    )


def bf16_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if weight.dtype != torch.bfloat16 or weight.stride(1) != 1:
        raise ValueError(f"bf16_linear takes a row-major bf16 weight, got {weight.dtype} {weight.stride()}")
    n, k = weight.shape
    x2 = x.reshape(-1, k).float()
    m = x2.shape[0]
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    y = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if m:
        _bf16_gemv_kernel[(triton.cdiv(m, ROWS), triton.cdiv(n, BLOCK_N))](
            x2, weight.view(torch.int16), y, m, n, k, x2.stride(0), weight.stride(0), y.stride(0),
            ROWS=ROWS, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=NUM_WARPS,
        )
    return y.reshape(*x.shape[:-1], n)


class Bf16HeadMethod(UnquantizedEmbeddingMethod):
    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if bias is not None:
            raise ValueError("the bf16 head has no bias")
        return bf16_linear(x, layer.weight)
