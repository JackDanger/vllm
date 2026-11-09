"""Skinny fp16 GEMM for gfx906 decode.

rocBLAS serves an fp16 GEMM with up to a few dozen activation rows on gfx906 at about 5% of HBM
bandwidth (a 4096x2560 weight takes ~460 us at 1-16 rows against ~26 us at bandwidth), and decode
issues one per dense projection per layer. The broadcast kernel streams each weight tile once for all rows;
its cost grows with the row count, so past 16 rows a tiled `tl.dot` kernel takes over except on
tall-K, narrow-N weights, and both beat rocBLAS up to the 64-row decode ceiling.
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_ROWS = 64
MAX_BROADCAST_ROWS = 16
SMALL_K = 512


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


@triton.jit
def _small_m_gemm_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
    HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m[:, None] * stride_xm + k[None, :],
                    mask=(m[:, None] < M) & (k[None, :] < K), other=0.0)
        w = tl.load(w_ptr + n[None, :] * stride_wn + k[:, None],
                    mask=(n[None, :] < N) & (k[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc)
    if HAS_BIAS:
        acc += tl.load(b_ptr + n, mask=n < N, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + m[:, None] * stride_ym + n[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=(m[:, None] < M) & (n[None, :] < N))


def _use_tiled(m: int, n: int, k: int) -> bool:
    return m > MAX_BROADCAST_ROWS and (m > 32 or n >= 2048 or k <= SMALL_K)


def _tiled_gemm(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    m, k = x2.shape
    n = weight.size(0)
    y = torch.empty(m, n, dtype=x2.dtype, device=x2.device)
    block_n = 128 if k <= SMALL_K else 16
    block_k = 64 if k >= 8192 else 32
    _small_m_gemm_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, 16))](
        x2, weight, bias if bias is not None else weight, y, m, n, k,
        x2.stride(0), weight.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BLOCK_M=16, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=2,
    )
    return y


def skinny_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.dim() == 2
        and weight.stride(1) == 1
        and x.numel() // x.size(-1) <= MAX_ROWS
    )


def _launch_shape(n: int, k: int, rows: int) -> tuple[int, int, int]:
    if rows >= 8:
        return (2 if k >= 8192 else 4), 512, 1
    if n >= 16384:
        return 16, 512, 4
    if k >= 8192:
        return (2, 2048, 2) if rows > 2 else (1, 2048, 2 if rows == 1 else 1)
    if k <= 256:
        return 8, 256, 1
    if k <= 512:
        return 4, 512, 1
    if n <= 32:
        return 1, 1024, 2 if rows > 1 else 1
    if rows > 2 or (rows == 2 and n >= 2560):
        return 4, 512, 1
    return 2, 1024, 1


def skinny_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    logger.info_once("gfx906 fast path: skinny fp16 GEMM for 1-%d rows", MAX_ROWS)
    n, k = weight.shape
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    if _use_tiled(m, n, k):
        return _tiled_gemm(x2, weight, bias).reshape(*x.shape[:-1], n)
    rows = triton.next_power_of_2(m)
    if rows != m:
        x2 = torch.cat([x2, x2.new_zeros(rows - m, k)])
    y = torch.empty(rows, n, dtype=x.dtype, device=x.device)
    block_n, block_k, num_warps = _launch_shape(n, k, rows)
    _skinny_gemm_kernel[(triton.cdiv(n, block_n),)](
        x2, weight, bias if bias is not None else weight, y, n, k,
        x2.stride(0), weight.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, ROWS=rows, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return y[:m].reshape(*x.shape[:-1], n)
