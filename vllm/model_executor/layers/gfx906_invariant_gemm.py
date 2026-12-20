# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from functools import cache
from pathlib import Path

import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna3

from vllm.logger import init_logger
from vllm.triton_utils import triton

logger = init_logger(__name__)

TILES_PATH = Path(__file__).with_name("gfx906_invariant_gemm_tiles.json")
LANES = 64
DEFAULT_K_LAYOUT = (4, 16, 1)
K_LAYOUTS = {
    (1024, 3072): (4, 4, 4),
    (3072, 1024): (4, 4, 4),
    (3072, 3072): (4, 4, 4),
    (3072, 384): (4, 16, 1),
    (4608, 3072): (4, 4, 4),
    (512, 3072): (4, 8, 2),
}
ROW_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 2048)


@gluon.jit
def _dot2(a, b, c):
    return gl.inline_asm_elementwise("v_dot2_f32_f16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit(do_not_specialize=["M"])
def _invariant_gemm_kernel(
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

    first_row = gl.program_id(1) * ROWS
    n = gl.program_id(0) * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LW))
    kw = gl.arange(0, KT, layout=gl.SliceLayout(0, LW))
    m = first_row + gl.arange(0, ROWS, layout=gl.SliceLayout(1, LX))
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
            acc = _dot2(gl.expand_dims(w, 1), gl.expand_dims(x, 0), acc)
    for k0 in range(k_full, K2, KT):
        w = gl.load(w32 + (w_off + k0), mask=gl.expand_dims(kw + k0 < K2, 0), other=0)
        x = gl.load(x32 + (x_off + k0), mask=gl.expand_dims(kx + k0 < K2, 0), other=0)
        acc = _dot2(gl.expand_dims(w, 1), gl.expand_dims(x, 0), acc)

    out = gl.sum(acc, axis=2)
    n_y = gl.program_id(0) * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LY))
    m_y = first_row + gl.arange(0, ROWS, layout=gl.SliceLayout(0, LY))
    if HAS_BIAS:
        out += gl.expand_dims(gl.load(b_ptr + n_y, mask=n_y < N, other=0.0).to(gl.float32), 1)
    gl.store(y_ptr + gl.expand_dims(m_y, 0) * stride_ym + gl.expand_dims(n_y, 1),
             out.to(y_ptr.dtype.element_ty), mask=gl.expand_dims(n_y < N, 1) & gl.expand_dims(m_y < M, 0))


@cache
def _tuned() -> dict[tuple[int, int], dict]:
    if not TILES_PATH.exists():
        return {}
    tuned = {tuple(int(v) for v in key.split("x")): entry for key, entry in json.loads(TILES_PATH.read_text()).items()}
    for shape, entry in tuned.items():
        if tuple(entry["k_layout"]) != k_layout(*shape):
            raise ValueError(f"{TILES_PATH.name} tiles {shape} for K layout {entry['k_layout']}, "
                             f"but its summation order is pinned to {k_layout(*shape)}")
    return tuned


def k_layout(n: int, k: int) -> tuple[int, int, int]:
    return K_LAYOUTS.get((n, k), DEFAULT_K_LAYOUT)


def row_bucket(m: int) -> int:
    return next((b for b in ROW_BUCKETS if m <= b), ROW_BUCKETS[-1])


def default_tile(m: int, wk: int) -> tuple[int, int, int, int, int, int]:
    lanes = LANES // wk
    if m <= 4:
        return 2, triton.next_power_of_2(m), lanes, 1, 2, 4
    if m <= 64:
        return 2, 4, max(1, lanes // 2), min(2, lanes), 2, 4
    return 4, 8, max(1, lanes // 4), min(4, lanes), 1, 4


def tile(m: int, n: int, k: int) -> tuple[int, int, int, int, int, int]:
    entry = _tuned().get((n, k))
    chosen = entry["tiles"].get(str(row_bucket(m))) if entry else None
    return tuple(chosen) if chosen else default_tile(m, k_layout(n, k)[1])


def invariant_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.dim() == 2
        and weight.stride(1) == 1
        and weight.size(1) % 2 == 0
        and weight.stride(0) % 2 == 0
        and weight.data_ptr() % 4 == 0
    )


def invariant_gemm_with(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, y: torch.Tensor,
                        layout: tuple[int, int, int], tiling: tuple[int, int, int, int, int, int]) -> None:
    m, k = x2.shape
    n = weight.size(0)
    vec, wk, warps_k = layout
    tn, tm, wn, wm, unroll, num_warps = tiling
    if wn * wm * wk != LANES or num_warps % warps_k:
        raise ValueError(f"tiling {tiling} does not fit K layout {layout}")
    _invariant_gemm_kernel[(triton.cdiv(n, tn * wn * (num_warps // warps_k)), triton.cdiv(m, tm * wm))](
        x2, weight, bias if bias is not None else weight, y, m, n, k // 2,
        x2.stride(0) // 2, weight.stride(0) // 2, y.stride(0),
        HAS_BIAS=bias is not None, TN=tn, TM=tm, WN=wn, WM=wm, WK=wk, UNROLL=unroll, WARPS_K=warps_k,
        VEC=vec, num_warps=num_warps,
    )


def invariant_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    n, k = weight.shape
    if (n, k) not in _tuned():
        logger.info_once("gfx906 invariant GEMM: untuned weight shape n=%d k=%d", n, k)
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1 or x2.stride(0) % 2 or x2.data_ptr() % 4:
        x2 = x2.contiguous()
    m = x2.shape[0]
    y = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if m:
        invariant_gemm_with(x2, weight, bias, y, k_layout(n, k), tile(m, n, k))
    return y.reshape(*x.shape[:-1], n)


def warm_invariant_gemm(weight: torch.Tensor) -> None:
    for bucket in ROW_BUCKETS:
        invariant_gemm(torch.zeros(bucket, weight.size(1), dtype=weight.dtype, device=weight.device), weight, None)
