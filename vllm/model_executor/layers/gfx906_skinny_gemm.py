"""Skinny fp16 GEMM for gfx906 decode.

rocBLAS serves an fp16 GEMM with up to a few dozen activation rows on gfx906 at about 5% of HBM
bandwidth (a 4096x2560 weight takes ~460 us at 1-16 rows against ~26 us at bandwidth), and decode
issues one per dense projection per layer. The dot2 kernel streams each weight tile once for all
rows and multiplies fp16 pairs with `v_dot2_f32_f16` into fp32 lanes that are reduced once at the
end, so past a few rows it is bounded by that instruction rather than by the conversions and
per-step reductions of an fp32 broadcast. Short-K weights past 16 rows go to a tiled `tl.dot`
kernel instead; both beat rocBLAS up to the 64-row decode ceiling.
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_ROWS = 64
SMALL_K = 512
_NON_FINITE: dict[int, torch.Tensor] = {}


def _non_finite_counter(device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _NON_FINITE:
        _NON_FINITE[index] = torch.zeros(4, dtype=torch.int64, device=device)
    return _NON_FINITE[index]


def non_finite_outputs(device: torch.device) -> dict[str, int]:
    """Non-finite dot2 GEMM outputs and inputs on this device since startup, and the last bad output's shape."""
    out, inp, n, k = (int(v) for v in _non_finite_counter(device).tolist())
    return {"out": out, "in": inp, "last_n": n, "last_k": k}


@triton.jit
def _dot2(a, b, c):
    return tl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _dot2_gemm_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, bad_ptr, M, N, K2, stride_xm2, stride_wn2, stride_ym,
    HAS_BIAS: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K2: tl.constexpr,
):
    n_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_idx = tl.arange(0, ROWS)
    n_mask = n_idx < N
    m_mask = m_idx < M
    x32 = x_ptr.to(tl.pointer_type(tl.int32))
    w32 = w_ptr.to(tl.pointer_type(tl.int32))
    acc = tl.zeros((BLOCK_N, ROWS, BLOCK_K2), dtype=tl.float32)
    bad_in = tl.zeros((ROWS, BLOCK_K2), dtype=tl.int32)
    for k0 in range(0, K2, BLOCK_K2):
        k_idx = k0 + tl.arange(0, BLOCK_K2)
        k_mask = k_idx < K2
        w = tl.load(w32 + n_idx[:, None] * stride_wn2 + k_idx[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0)
        x = tl.load(x32 + m_idx[:, None] * stride_xm2 + k_idx[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0)
        bad_in += (((x & 0x7C00) == 0x7C00) | ((x & 0x7C000000) == 0x7C000000)).to(tl.int32)
        acc = _dot2(tl.broadcast_to(w[:, None, :], (BLOCK_N, ROWS, BLOCK_K2)),
                    tl.broadcast_to(x[None, :, :], (BLOCK_N, ROWS, BLOCK_K2)), acc)
    out = tl.sum(acc, axis=2)
    if HAS_BIAS:
        out += tl.load(b_ptr + n_idx, mask=n_mask, other=0.0).to(tl.float32)[:, None]
    valid = n_mask[:, None] & m_mask[None, :]
    bad_out = tl.sum(tl.reshape((valid & ((out != out) | (tl.abs(out) > 65504.0))).to(tl.int32),
                                (BLOCK_N * ROWS,)), axis=0)
    if bad_out > 0:
        tl.atomic_add(bad_ptr, bad_out.to(tl.int64))
        tl.atomic_xchg(bad_ptr + 2, tl.zeros((), dtype=tl.int64) + N)
        tl.atomic_xchg(bad_ptr + 3, tl.zeros((), dtype=tl.int64) + K2 * 2)
    if tl.program_id(0) == 0:
        bad_x = tl.sum(tl.reshape(bad_in, (ROWS * BLOCK_K2,)), axis=0)
        if bad_x > 0:
            tl.atomic_add(bad_ptr + 1, bad_x.to(tl.int64))
    tl.store(y_ptr + m_idx[None, :] * stride_ym + n_idx[:, None], out.to(y_ptr.dtype.element_ty),
             mask=valid)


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


def _tiled_gemm(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, y: torch.Tensor):
    m, k = x2.shape
    n = weight.size(0)
    _small_m_gemm_kernel[(triton.cdiv(n, 128), triton.cdiv(m, 16))](
        x2, weight, bias if bias is not None else weight, y, m, n, k,
        x2.stride(0), weight.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BLOCK_M=16, BLOCK_N=128, BLOCK_K=32, num_warps=2,
    )


def skinny_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.dim() == 2
        and weight.stride(1) == 1
        and weight.size(1) % 2 == 0
        and weight.stride(0) % 2 == 0
        and weight.data_ptr() % 4 == 0
        and x.numel() // x.size(-1) <= MAX_ROWS
    )


def _launch_shape(n: int, k: int, rows: int) -> tuple[int, int, int]:
    if k >= 8192:
        return {1: (1, 512, 4), 2: (1, 512, 4), 4: (1, 256, 4), 8: (1, 128, 4),
                16: (2, 256, 4), 32: (4, 128, 4)}.get(rows, (8, 64, 4))
    if k <= SMALL_K:
        return (8, 32, 2) if rows <= 16 else (8, 32, 4)
    if n <= 64:
        return (1, 512, 4) if rows <= 2 else (1, 256, 4)
    if n >= 16384:
        return {1: (2, 256, 1), 2: (8, 128, 4), 4: (4, 64, 1), 8: (8, 64, 2),
                16: (16, 32, 2)}.get(rows, (8, 32, 4))
    if n < 1024:
        return {1: (1, 512, 2), 2: (2, 256, 2), 4: (2, 256, 4), 8: (2, 128, 4),
                16: (2, 64, 4), 32: (4, 64, 4)}.get(rows, (4, 32, 4))
    return {1: (2, 256, 2), 2: (2, 256, 2), 4: (4, 256, 4), 8: (8, 64, 4),
            16: (8, 32, 2)}.get(rows, (8, 32, 4))


def skinny_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    logger.info_once("gfx906 fast path: skinny fp16 GEMM (dot2) for 1-%d rows", MAX_ROWS)
    n, k = weight.shape
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1 or x2.stride(0) % 2 or x2.data_ptr() % 4:
        x2 = x2.contiguous()
    m = x2.shape[0]
    y = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if m > 16 and k <= SMALL_K:
        _tiled_gemm(x2, weight, bias, y)
        return y.reshape(*x.shape[:-1], n)
    rows = triton.next_power_of_2(m)
    block_n, block_k2, num_warps = _launch_shape(n, k, rows)
    _dot2_gemm_kernel[(triton.cdiv(n, block_n),)](
        x2, weight, bias if bias is not None else weight, y, _non_finite_counter(x.device), m, n, k // 2,
        x2.stride(0) // 2, weight.stride(0) // 2, y.stride(0),
        HAS_BIAS=bias is not None, ROWS=rows, BLOCK_N=block_n, BLOCK_K2=block_k2,
        num_warps=num_warps,
    )
    return y.reshape(*x.shape[:-1], n)
