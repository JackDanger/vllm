# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""int4 Engram tables in pinned host memory, gathered and dequantized on gfx906.

Each table row is `dim` values in groups of `group` channels: packed nibbles
(two per byte, low nibble first) plus an fp16 scale and fp16 zero point per
group, value = (nibble - zero) * scale. Each tensor-parallel rank pins only the
rows of the hash heads it owns and reads them through UVA, so the host holds
one copy of every table across all ranks.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["hashes_stride", "vocab_start", "vocab_end"])
def _lookup_norm_int4_kernel(
    packed_ptr,
    scales_ptr,
    zeros_ptr,
    hashes_ptr,
    gamma_ptr,
    out_ptr,
    hashes_stride,
    vocab_start,
    vocab_end,
    eps,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, BLOCK_H)[:, None]
    lanes = tl.arange(0, BLOCK_D)[None, :]
    head_mask = heads < HEADS
    mask = head_mask & (lanes < DIM)
    bucket = tl.load(
        hashes_ptr + token * hashes_stride + heads, mask=head_mask, other=-1
    ).to(tl.int64)
    found = head_mask & (bucket >= vocab_start) & (bucket < vocab_end)
    row = tl.where(found, bucket - vocab_start, 0)
    live = mask & found
    byte = tl.load(packed_ptr + row * (DIM // 2) + lanes // 2, mask=live, other=0)
    nibble = ((byte.to(tl.int32) >> ((lanes % 2) * 4)) & 15).to(tl.float32)
    groups = DIM // GROUP
    group = lanes // GROUP
    scale = tl.load(scales_ptr + row * groups + group, mask=live, other=0.0)
    zero = tl.load(zeros_ptr + row * groups + group, mask=live, other=0.0)
    x = (nibble - zero.to(tl.float32)) * scale.to(tl.float32)
    x = tl.where(live, x, 0.0)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / DIM + eps)[:, None]
    gamma = tl.load(gamma_ptr + heads * DIM + lanes, mask=mask, other=0.0)
    tl.store(
        out_ptr + (token * HEADS + heads) * DIM + lanes,
        (x * rstd * gamma.to(tl.float32)).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def lookup_norm_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    hashes: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    gamma: torch.Tensor,
    group: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Gather, dequantize and RMS-normalize int4 Engram rows per head.

    Args:
        packed: `[rows, dim // 2]` uint8 nibbles (possibly a UVA view).
        scales: `[rows, dim // group]` per-group scales.
        zeros: `[rows, dim // group]` per-group zero points.
        hashes: `[T, heads]` global buckets; one outside
            `[vocab_start, vocab_end)` zeroes its head.
        gamma: `[heads, dim]` per-head norm weights.

    Returns:
        `[T, heads * dim]` normalized rows.
    """
    num_tokens, heads = hashes.shape
    dim = packed.shape[1] * 2
    assert dim % group == 0 and scales.shape[1] == dim // group
    assert gamma.shape == (heads, dim) and hashes.stride(1) == 1
    out = torch.empty(num_tokens, heads * dim, dtype=dtype, device=hashes.device)
    if num_tokens == 0 or heads == 0:
        return out.zero_()
    _lookup_norm_int4_kernel[(num_tokens,)](
        packed,
        scales,
        zeros,
        hashes,
        gamma,
        out,
        hashes.stride(0),
        vocab_start,
        vocab_end,
        torch.finfo(torch.float32).eps,
        HEADS=heads,
        DIM=dim,
        GROUP=group,
        BLOCK_H=triton.next_power_of_2(heads),
        BLOCK_D=triton.next_power_of_2(dim),
        num_warps=4,
    )
    return out


def quantize_rows_int4(rows: torch.Tensor, group: int):
    """Asymmetric round-to-nearest int4 of `[n, dim]` rows (the layout above)."""
    n, dim = rows.shape
    x = rows.float().view(n, dim // group, group)
    low, high = x.amin(-1), x.amax(-1)
    scale = ((high - low) / 15).clamp_min(1e-8)
    zero = (-low / scale).round().clamp(0, 15)
    q = (x / scale[..., None] + zero[..., None]).round().clamp(0, 15).to(torch.uint8)
    q = q.view(n, dim)
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    return packed.contiguous(), scale.half(), zero.half()


def dequantize_rows_int4(packed, scales, zeros, group):
    low, high = packed & 15, packed >> 4
    q = torch.stack((low, high), -1).flatten(1).float()
    n, dim = q.shape
    q = q.view(n, dim // group, group)
    return ((q - zeros.float()[..., None]) * scales.float()[..., None]).view(n, dim)
