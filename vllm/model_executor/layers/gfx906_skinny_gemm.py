"""Skinny fp16 GEMM for gfx906 decode.

rocBLAS serves an fp16 GEMM with 1-4 activation rows on gfx906 at about 5% of HBM bandwidth (a
4096x2560 weight takes ~475 us against ~25 us at bandwidth), and decode issues one per dense
projection per layer. This kernel streams each weight tile once for all rows and runs at 85-95%
of the bandwidth a device copy reaches.
"""

import torch

from vllm.triton_utils import tl, triton

MAX_ROWS = 4


@triton.jit
def _skinny_gemm_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, N, K, stride_xm, stride_wn, stride_ym,
    HAS_BIAS: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    n_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    m_idx = tl.arange(0, ROWS)
    n_mask = n_idx < N
    acc = tl.zeros((BLOCK_N, ROWS), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_idx < K
        w = tl.load(w_ptr + n_idx[:, None] * stride_wn + k_idx[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        x = tl.load(x_ptr + m_idx[:, None] * stride_xm + k_idx[None, :],
                    mask=k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w[:, None, :] * x[None, :, :], axis=2)
    if HAS_BIAS:
        acc += tl.load(b_ptr + n_idx, mask=n_mask, other=0.0).to(tl.float32)[:, None]
    tl.store(y_ptr + m_idx[None, :] * stride_ym + n_idx[:, None], acc.to(y_ptr.dtype.element_ty),
             mask=n_mask[:, None])


def skinny_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.dim() == 2
        and weight.stride(1) == 1
        and x.numel() // x.size(-1) <= MAX_ROWS
    )


def skinny_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    n, k = weight.shape
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    rows = 1 if m <= 1 else (2 if m == 2 else 4)
    if rows != m:
        x2 = torch.cat([x2, x2.new_zeros(rows - m, k)])
    y = torch.empty(rows, n, dtype=x.dtype, device=x.device)
    block_n = 16 if n >= 16384 else 4
    block_k = 1024 if (rows == 1 and k >= 2048 and n < 16384) else 512
    _skinny_gemm_kernel[(triton.cdiv(n, block_n),)](
        x2, weight, bias if bias is not None else weight, y, n, k,
        x2.stride(0), weight.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, ROWS=rows, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return y[:m].reshape(*x.shape[:-1], n)
