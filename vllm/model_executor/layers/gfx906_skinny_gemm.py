"""Skinny fp16 GEMM for gfx906 decode.

rocBLAS serves an fp16 GEMM with up to a few dozen activation rows on gfx906 at about 5% of HBM
bandwidth (a 4096x2560 weight takes ~460 us at 1-16 rows against ~26 us at bandwidth), and decode
issues one per dense projection per layer. Three kernels share the work, each (shape, rows) routed to
whichever measured fastest:

- the register-tiled dot2 kernel (Gluon) gives every lane a TN x TM block of outputs and a strip of
  K split across WK lanes, multiplies fp16 pairs with `v_dot2_f32_f16`, and addresses the weight
  and activations with buffer loads, so its inner loop is loads and dot2 with no address arithmetic.
  A lane reads VEC consecutive words of each row per step (a shape's optional ninth field, 1 when
  absent): with one word every load is a 4-byte `buffer_load_dword`, too few bytes in flight per wave
  to stream a large weight at HBM bandwidth; four make them 16-byte `dwordx4`;
- the broadcast dot2 kernel streams each weight tile once for all rows, the fastest at one or two;
- a tiled `tl.dot` kernel, for the shapes neither dot2 kernel wins.

A large fp32 weight with a few fp32 rows (an fp32 LM head at decode or speculative verify) gets
rocBLAS's single-precision GEMM at ~320 GB/s; `skinny_fp32_gemv` streams it once for all rows with
fp32 multiply-adds at ~780-820 GB/s.
"""

import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna3

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_ROWS = 64
SMALL_K = 512
FP32_GEMV_MAX_ROWS = 8
FP32_GEMV_MIN_WEIGHT = 1 << 24
FP32_GEMV_LAUNCH = {1: (4, 512, 2)}
FP32_GEMV_DEFAULT_LAUNCH = (8, 512, 1)


@triton.jit
def _fp32_gemv_kernel(x_ptr, w_ptr, y_ptr, m, n, k, stride_x, stride_w, stride_y,
                      ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < n
    rows = tl.arange(0, ROWS)
    row_mask = rows < m
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for start in range(0, k, BLOCK_K):
        ks = start + tl.arange(0, BLOCK_K)
        k_mask = ks < k
        w = tl.load(w_ptr + cols[:, None] * stride_w + ks[None, :],
                    mask=col_mask[:, None] & k_mask[None, :], other=0.0)
        x = tl.load(x_ptr + rows[:, None] * stride_x + ks[None, :],
                    mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    tl.store(y_ptr + rows[:, None] * stride_y + cols[None, :], acc,
             mask=row_mask[:, None] & col_mask[None, :])


def skinny_fp32_gemv_applies(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> bool:
    return (
        bias is None
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and weight.dim() == 2
        and weight.stride(1) == 1
        and weight.numel() >= FP32_GEMV_MIN_WEIGHT
        and x.numel() // x.size(-1) <= FP32_GEMV_MAX_ROWS
    )


def skinny_fp32_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    logger.info_once("gfx906 fast path: skinny fp32 GEMV for 1-%d rows of a large fp32 weight",
                     FP32_GEMV_MAX_ROWS)
    n, k = weight.shape
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    y = torch.empty(m, n, dtype=torch.float32, device=x.device)
    block_n, block_k, num_warps = FP32_GEMV_LAUNCH.get(m, FP32_GEMV_DEFAULT_LAUNCH)
    _fp32_gemv_kernel[(triton.cdiv(n, block_n),)](
        x2, weight, y, m, n, k, x2.stride(0), weight.stride(0), y.stride(0),
        ROWS=triton.next_power_of_2(m), BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps,
    )
    return y.reshape(*x.shape[:-1], n)


@triton.jit
def _dot2(a, b, c):
    return tl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _dot2_gemm_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, M, N, K2, stride_xm2, stride_wn2, stride_ym,
    HAS_BIAS: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K2: tl.constexpr,
):
    n_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_idx = tl.arange(0, ROWS)
    n_mask = n_idx < N
    m_mask = m_idx < M
    x32 = x_ptr.to(tl.pointer_type(tl.int32))
    w32 = w_ptr.to(tl.pointer_type(tl.int32))
    acc = tl.zeros((BLOCK_N, ROWS, BLOCK_K2), dtype=tl.float32)
    for k0 in range(0, K2, BLOCK_K2):
        k_idx = k0 + tl.arange(0, BLOCK_K2)
        k_mask = k_idx < K2
        w = tl.load(w32 + n_idx[:, None] * stride_wn2 + k_idx[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0)
        x = tl.load(x32 + m_idx[:, None] * stride_xm2 + k_idx[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0)
        acc = _dot2(tl.broadcast_to(w[:, None, :], (BLOCK_N, ROWS, BLOCK_K2)),
                    tl.broadcast_to(x[None, :, :], (BLOCK_N, ROWS, BLOCK_K2)), acc)
    out = tl.sum(acc, axis=2)
    if HAS_BIAS:
        out += tl.load(b_ptr + n_idx, mask=n_mask, other=0.0).to(tl.float32)[:, None]
    tl.store(y_ptr + m_idx[None, :] * stride_ym + n_idx[:, None], out.to(y_ptr.dtype.element_ty),
             mask=n_mask[:, None] & m_mask[None, :])


@gluon.jit
def _gl_dot2(a, b, c):
    return gl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _register_tiled_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, M, N, K2, stride_xm2, stride_wn2, stride_ym,
    HAS_BIAS: gl.constexpr, TN: gl.constexpr, TM: gl.constexpr, WN: gl.constexpr, WM: gl.constexpr,
    WK: gl.constexpr, UNROLL: gl.constexpr, WARPS_K: gl.constexpr, VEC: gl.constexpr,
):
    NW: gl.constexpr = gl.num_warps()
    L3: gl.constexpr = gl.BlockedLayout([TN, TM, VEC], [WN, WM, WK], [NW // WARPS_K, 1, WARPS_K], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(1, L3)
    LX: gl.constexpr = gl.SliceLayout(0, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BLOCK_N: gl.constexpr = TN * WN * (NW // WARPS_K)
    KT: gl.constexpr = VEC * WK * WARPS_K
    ROWS: gl.constexpr = TM * WM
    STEP: gl.constexpr = KT * UNROLL

    n = gl.program_id(0) * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LW))
    kw = gl.arange(0, KT, layout=gl.SliceLayout(0, LW))
    m = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LX))
    kx = gl.arange(0, KT, layout=gl.SliceLayout(0, LX))
    w32 = w_ptr.to(gl.pointer_type(gl.int32))
    x32 = x_ptr.to(gl.pointer_type(gl.int32))
    w_off = gl.expand_dims(gl.minimum(n, N - 1) * stride_wn2, 1) + gl.expand_dims(kw, 0)
    x_off = gl.expand_dims(gl.minimum(m, M - 1) * stride_xm2, 1) + gl.expand_dims(kx, 0)

    acc = gl.zeros((BLOCK_N, ROWS, KT), gl.float32, L3)
    k_full = (K2 // STEP) * STEP
    for k0 in range(0, k_full, STEP):
        for u in gl.static_range(UNROLL):
            w = cdna3.buffer_load(w32 + (k0 + u * KT), w_off)
            x = cdna3.buffer_load(x32 + (k0 + u * KT), x_off)
            acc = _gl_dot2(gl.expand_dims(w, 1), gl.expand_dims(x, 0), acc)
    for k0 in range(k_full, K2, KT):
        w = gl.load(w32 + (w_off + k0), mask=gl.expand_dims(kw + k0 < K2, 0), other=0)
        x = gl.load(x32 + (x_off + k0), mask=gl.expand_dims(kx + k0 < K2, 0), other=0)
        acc = _gl_dot2(gl.expand_dims(w, 1), gl.expand_dims(x, 0), acc)

    out = gl.sum(acc, axis=2)
    n_y = gl.program_id(0) * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LY))
    m_y = gl.arange(0, ROWS, layout=gl.SliceLayout(0, LY))
    if HAS_BIAS:
        out += gl.expand_dims(gl.load(b_ptr + n_y, mask=n_y < N, other=0.0).to(gl.float32), 1)
    gl.store(y_ptr + gl.expand_dims(m_y, 0) * stride_ym + gl.expand_dims(n_y, 1),
             out.to(y_ptr.dtype.element_ty), mask=gl.expand_dims(n_y < N, 1) & gl.expand_dims(m_y < M, 0))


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


REGISTER_TILED: dict[tuple[int, int], dict[int, tuple[int, int, int, int, int, int, int, int]]] = {
    (1, 2560): {2: (2, 2, 1, 1, 64, 2, 8, 8), 4: (2, 4, 1, 1, 64, 1, 8, 8), 8: (1, 8, 1, 1, 64, 2, 8, 8), 16: (1, 8, 1, 2, 32, 1, 8, 8), 32: (1, 32, 1, 1, 64, 1, 4, 4), 64: (1, 64, 1, 1, 64, 1, 4, 4)},
    (16, 3072): {1: (2, 1, 1, 1, 64, 2, 8, 8), 2: (2, 2, 1, 1, 64, 2, 8, 8), 4: (2, 4, 1, 1, 64, 1, 8, 8), 8: (1, 8, 1, 1, 64, 2, 8, 8)},
    (24, 2560): {2: (2, 2, 1, 1, 64, 2, 8, 8), 4: (2, 4, 1, 1, 64, 1, 8, 8), 8: (1, 8, 1, 1, 64, 2, 8, 8), 16: (1, 16, 1, 1, 64, 1, 4, 4), 32: (1, 32, 1, 1, 64, 1, 4, 4), 64: (1, 64, 1, 1, 64, 1, 4, 4)},
    (128, 3072): {1: (4, 1, 1, 1, 64, 2, 4, 4), 2: (2, 2, 1, 1, 64, 2, 4, 4), 4: (2, 4, 1, 1, 64, 1, 8, 8), 8: (1, 8, 1, 1, 64, 1, 8, 8)},
    (320, 2560): {2: (2, 2, 1, 1, 64, 1, 4, 4), 4: (2, 4, 1, 1, 64, 1, 4, 4), 8: (2, 8, 1, 1, 64, 1, 4, 4), 16: (2, 8, 1, 2, 32, 1, 4, 4), 32: (4, 8, 1, 4, 16, 2, 4, 8), 64: (8, 8, 1, 8, 8, 1, 8, 8)},
    (336, 10240): {2: (2, 2, 1, 1, 64, 2, 8, 8), 4: (4, 4, 1, 1, 64, 2, 8, 8), 8: (8, 8, 1, 1, 64, 2, 4, 4), 16: (2, 8, 2, 2, 16, 2, 4, 8), 32: (8, 8, 1, 4, 16, 2, 8, 8), 64: (8, 8, 1, 8, 8, 2, 8, 8)},
    (512, 2560): {2: (2, 2, 1, 1, 64, 1, 4, 4), 4: (2, 4, 1, 1, 64, 1, 4, 4), 8: (2, 4, 1, 2, 32, 2, 4, 4), 16: (2, 4, 1, 4, 16, 2, 4, 8), 32: (4, 16, 2, 2, 16, 2, 2, 4), 64: (4, 16, 1, 4, 16, 2, 1, 1)},
    (576, 3072): {1: (2, 1, 1, 1, 64, 2, 4, 4), 2: (2, 2, 1, 1, 64, 2, 4, 4), 4: (2, 4, 1, 1, 64, 2, 4, 4), 8: (2, 4, 1, 2, 32, 1, 4, 4)},
    (640, 2560): {2: (2, 2, 2, 1, 32, 2, 4, 4), 4: (2, 4, 1, 1, 64, 1, 4, 4), 8: (4, 2, 1, 4, 16, 1, 8, 8), 16: (2, 4, 1, 4, 16, 2, 4, 4), 32: (4, 16, 2, 2, 16, 2, 2, 4)},
    (768, 3072): {1: (2, 1, 1, 1, 64, 2, 8, 8), 2: (2, 2, 2, 1, 32, 2, 8, 8), 8: (4, 2, 1, 4, 16, 1, 8, 8)},
    (1024, 3072): {1: (2, 1, 1, 1, 64, 1, 8, 8), 2: (2, 2, 2, 1, 32, 2, 4, 4), 4: (4, 2, 1, 2, 32, 1, 8, 8), 8: (4, 4, 1, 2, 32, 1, 4, 4)},
    (1536, 3072): {1: (1, 1, 1, 1, 64, 2, 1, 2, 4), 2: (2, 2, 1, 1, 64, 1, 4, 4), 4: (2, 2, 1, 2, 32, 4, 1, 2, 4), 8: (4, 8, 1, 1, 64, 2, 2, 4)},
    (2048, 1024): {1: (2, 1, 1, 1, 64, 2, 4, 4), 2: (2, 2, 1, 1, 64, 2, 4, 4), 4: (2, 4, 1, 1, 64, 1, 4, 4), 8: (2, 8, 1, 1, 64, 2, 2, 4)},
    (2048, 3072): {1: (1, 1, 1, 1, 64, 2, 1, 2, 4), 2: (2, 2, 2, 1, 32, 2, 8, 8), 4: (4, 4, 1, 1, 64, 2, 4, 4), 8: (4, 4, 2, 2, 16, 2, 4, 4)},
    (2560, 160): {2: (2, 2, 4, 1, 16, 2, 1, 1), 4: (2, 4, 2, 1, 32, 1, 1, 4), 8: (2, 4, 2, 2, 16, 1, 1, 4), 16: (2, 4, 1, 4, 16, 1, 1, 4), 32: (4, 8, 2, 4, 8, 2, 1, 1)},
    (2560, 1536): {2: (2, 2, 1, 1, 64, 2, 2, 4), 4: (4, 4, 1, 1, 64, 1, 4, 4), 8: (2, 4, 1, 2, 32, 2, 1, 1), 16: (4, 8, 1, 2, 32, 2, 1, 2), 32: (4, 8, 1, 4, 16, 1, 1, 2)},
    (2560, 2560): {8: (8, 4, 1, 2, 32, 2, 1, 1), 16: (8, 4, 1, 4, 16, 2, 1, 1), 32: (8, 4, 1, 8, 8, 2, 1, 2)},
    (3072, 384): {1: (2, 1, 2, 1, 32, 2, 1, 4), 2: (2, 2, 2, 1, 32, 2, 1, 4), 4: (2, 4, 2, 1, 32, 1, 1, 2), 8: (2, 4, 1, 2, 32, 1, 1, 4)},
    (3072, 1536): {1: (1, 1, 1, 1, 64, 2, 1, 2, 4), 2: (4, 2, 1, 1, 64, 1, 4, 4), 4: (2, 2, 1, 2, 32, 4, 1, 2, 4), 8: (2, 4, 1, 2, 32, 1, 1, 1)},
    (3072, 2048): {1: (2, 1, 1, 1, 64, 2, 8, 8), 2: (2, 2, 1, 1, 64, 2, 8, 8), 4: (4, 4, 1, 1, 64, 1, 4, 4), 8: (2, 8, 1, 1, 64, 2, 2, 8)},
    (3072, 2304): {1: (2, 1, 1, 1, 64, 2, 8, 8), 2: (1, 1, 1, 2, 32, 4, 1, 2, 4), 4: (2, 2, 1, 2, 32, 4, 1, 4, 4), 8: (4, 8, 2, 1, 32, 2, 1, 1)},
    (3072, 3456): {1: (1, 1, 2, 1, 32, 4, 1, 2, 4), 4: (2, 4, 2, 1, 32, 1, 2, 4), 8: (8, 4, 1, 2, 32, 2, 1, 1)},
    (3072, 4096): {1: (4, 1, 1, 1, 64, 2, 8, 8), 2: (2, 2, 1, 1, 64, 2, 8, 8), 4: (4, 4, 1, 1, 64, 2, 8, 8), 8: (8, 8, 1, 1, 64, 2, 4, 4)},
    (3584, 2560): {8: (8, 4, 1, 2, 32, 2, 1, 1), 16: (8, 4, 1, 4, 16, 2, 1, 1), 32: (8, 4, 1, 8, 8, 2, 1, 1)},
    (3648, 3072): {1: (2, 1, 1, 1, 64, 2, 8, 8), 2: (4, 2, 1, 1, 64, 1, 8, 8), 4: (4, 4, 1, 1, 64, 1, 4, 4), 8: (4, 8, 2, 1, 32, 2, 4, 4)},
    (4096, 1024): {1: (1, 1, 1, 1, 64, 2, 1, 8, 4), 2: (2, 2, 1, 1, 64, 2, 4, 4), 4: (2, 4, 1, 1, 64, 2, 4, 4), 8: (8, 2, 1, 4, 16, 2, 4, 8)},
    (4096, 2560): {8: (4, 8, 2, 1, 32, 2, 1, 1), 16: (4, 8, 1, 2, 32, 2, 1, 4), 32: (4, 8, 2, 4, 8, 1, 1, 2)},
    (4096, 3072): {1: (2, 1, 1, 1, 64, 1, 8, 8), 2: (2, 2, 1, 1, 64, 2, 4, 4), 4: (4, 4, 1, 1, 64, 2, 4, 4), 8: (4, 8, 2, 1, 32, 2, 4, 4)},
    (4608, 3072): {1: (2, 1, 1, 1, 64, 2, 8, 8), 4: (4, 4, 1, 1, 64, 1, 4, 4), 8: (4, 8, 2, 1, 32, 2, 4, 4)},
    (5696, 3072): {1: (2, 1, 1, 1, 64, 1, 4, 4), 4: (8, 4, 1, 1, 64, 1, 4, 4), 8: (4, 8, 2, 1, 32, 2, 4, 4)},
    (6912, 3072): {1: (2, 1, 1, 1, 64, 2, 8, 8), 4: (4, 4, 1, 1, 64, 1, 4, 4), 8: (4, 8, 2, 1, 32, 2, 2, 4)},
    (10240, 320): {2: (2, 2, 4, 1, 16, 2, 1, 2), 4: (4, 2, 2, 2, 16, 2, 1, 2), 8: (4, 8, 8, 1, 8, 2, 1, 2), 16: (2, 16, 8, 1, 8, 1, 1, 4)},
    (10240, 2560): {16: (4, 8, 2, 2, 16, 2, 1, 4)},
    (62080, 2560): {16: (8, 4, 1, 4, 16, 1, 1, 4), 32: (8, 8, 2, 4, 8, 2, 1, 2)},
}


def _register_tiled_shape(m: int, n: int, k: int) -> tuple[int, ...] | None:
    by_rows = REGISTER_TILED.get((n, k))
    return by_rows.get(triton.next_power_of_2(m)) if by_rows else None


def _register_tiled_gemm(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, y: torch.Tensor,
                         shape: tuple[int, ...]):
    """`shape` is (TN, TM, WN, WM, WK, UNROLL, WARPS_K, num_warps[, VEC]), VEC 1 when absent."""
    m, k = x2.shape
    n = weight.size(0)
    tn, tm, wn, wm, wk, unroll, warps_k, num_warps = shape[:8]
    vec = shape[8] if len(shape) > 8 else 1
    _register_tiled_kernel[(triton.cdiv(n, tn * wn * (num_warps // warps_k)),)](
        x2, weight, bias if bias is not None else weight, y, m, n, k // 2,
        x2.stride(0) // 2, weight.stride(0) // 2, y.stride(0),
        HAS_BIAS=bias is not None, TN=tn, TM=tm, WN=wn, WM=wm, WK=wk, UNROLL=unroll, WARPS_K=warps_k,
        VEC=vec, num_warps=num_warps,
    )


def _tiled_shape(m: int, n: int, k: int) -> tuple[int, int, int, int] | None:
    if k <= SMALL_K:
        if m <= 16:
            return None
        if n >= 8192:
            return (32, 64, 32, 1) if m <= 32 else (32, 128, 16, 1)
        return 16, 128, 32, 2
    if m > 32 and k >= 2560 and n >= 4096:
        if n >= 16384:
            return 64, 128, 16, 1
        return (64, 64, 16, 1) if n >= 8192 else (32, 64, 32, 1)
    return None


def _tiled_gemm(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, y: torch.Tensor,
                shape: tuple[int, int, int, int]):
    m, k = x2.shape
    n = weight.size(0)
    block_m, block_n, block_k, num_warps = shape
    _small_m_gemm_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, block_m))](
        x2, weight, bias if bias is not None else weight, y, m, n, k,
        x2.stride(0), weight.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps,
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
    register_tiled = _register_tiled_shape(m, n, k)
    if register_tiled is not None:
        _register_tiled_gemm(x2, weight, bias, y, register_tiled)
        return y.reshape(*x.shape[:-1], n)
    tiled = _tiled_shape(m, n, k)
    if tiled is not None:
        _tiled_gemm(x2, weight, bias, y, tiled)
        return y.reshape(*x.shape[:-1], n)
    rows = triton.next_power_of_2(m)
    block_n, block_k2, num_warps = _launch_shape(n, k, rows)
    _dot2_gemm_kernel[(triton.cdiv(n, block_n),)](
        x2, weight, bias if bias is not None else weight, y, m, n, k // 2,
        x2.stride(0) // 2, weight.stride(0) // 2, y.stride(0),
        HAS_BIAS=bias is not None, ROWS=rows, BLOCK_N=block_n, BLOCK_K2=block_k2,
        num_warps=num_warps,
    )
    return y.reshape(*x.shape[:-1], n)
