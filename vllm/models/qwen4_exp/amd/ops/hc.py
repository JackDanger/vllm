# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD ROCm HyperConnection kernels for Qwen4Exp."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    row = pid // NUM_GROUPS

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM
    # A [GROUP_DIM] affine is shared; a [DIM] affine follows the grouped
    # checkpoint layout.
    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    # Gemma's (1 + w) affine is written this way to lower to an FMA.
    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return y


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def _hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # The constexpr loop is unrolled and keeps one stream live at a time.
    # Materializing [HC, BLOCK_SIZE] more than doubles latency at large M.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def _hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


MAX_FUSED_UP_ROWS = 2


@triton.jit
def _hc_up_gate_mix_kernel(lora_ptr, w_ptr, xn_ptr, y_ptr, M, stride_lora, stride_w, stride_xn, stride_y,
                           K: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr, ROWS: tl.constexpr,
                           BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr):
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < HC_DIM
    m = tl.arange(0, ROWS)
    m_mask = m < M
    k = tl.arange(0, BLOCK_K)
    k_mask = k < K
    x = tl.load(lora_ptr + m[:, None] * stride_lora + k[None, :], mask=m_mask[:, None] & k_mask[None, :],
                other=0.0).to(tl.float32) / HC
    x = (x * tl.sigmoid(x)).to(lora_ptr.dtype.element_ty).to(tl.float32)
    mixed = tl.zeros((BLOCK_D, ROWS), dtype=tl.float32)
    for stream in tl.static_range(HC):
        rows = stream * HC_DIM + d
        w = tl.load(w_ptr + rows[:, None] * stride_w + k[None, :], mask=d_mask[:, None] & k_mask[None, :],
                    other=0.0).to(tl.float32)
        gate = tl.sum(w[:, None, :] * x[None, :, :], axis=2).to(lora_ptr.dtype.element_ty).to(tl.float32)
        xn = tl.load(xn_ptr + m[None, :] * stride_xn + rows[:, None], mask=d_mask[:, None] & m_mask[None, :],
                     other=0.0).to(tl.float32)
        mixed += tl.sigmoid(gate) * xn
    mixed /= HC
    tl.store(y_ptr + m[None, :] * stride_y + d[:, None], mixed.to(y_ptr.dtype.element_ty),
             mask=d_mask[:, None] & m_mask[None, :])


def _hc_up_gate_mix(lora: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int) -> torch.Tensor:
    """hc_silu, the up projection and hc_gate_mix in one launch when it pays (1-2 rows, fp16 on gfx906).

    Rounds the silu output and the gate to the activation dtype where the separate kernels store
    them, so the result matches the three-kernel path bit for bit.
    """
    from vllm.platforms.rocm import on_gfx906

    m, k = lora.shape
    if not (on_gfx906() and m <= MAX_FUSED_UP_ROWS and lora.dtype == w_up.dtype == xn.dtype == torch.float16
            and lora.stride(1) == 1 and w_up.stride(1) == 1 and xn.stride(1) == 1):
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        gate = rocm_unquantized_gemm_impl(_hc_silu(lora, hc_count), w_up, None)
        return _hc_gate_mix(xn, gate, hc_count)
    hc_dim = w_up.size(0) // hc_count
    out = xn.new_empty(m, hc_dim)
    _hc_up_gate_mix_kernel[(triton.cdiv(hc_dim, 4),)](
        lora, w_up, xn, out, m, lora.stride(0), w_up.stride(0), xn.stride(0), out.stride(0),
        K=k, HC_DIM=hc_dim, HC=hc_count, ROWS=triton.next_power_of_2(m), BLOCK_D=4,
        BLOCK_K=triton.next_power_of_2(k), num_warps=1)
    return out


def _hc_up_gate_mix_fake(lora: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int) -> torch.Tensor:
    return xn.new_empty((lora.shape[0], w_up.shape[0] // hc_count))


_ZEROED: dict[int, torch.Tensor] = {}


EVENT_CAPACITY = 4096
EVENT_FIELDS = 4
_EVENTS: dict[int, torch.Tensor] = {}
_EVENTS_READ: dict[int, int] = {}
_SITES: list[str] = []


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _zeroed_counter(device: torch.device) -> torch.Tensor:
    index = _device_index(device)
    if index not in _ZEROED:
        _ZEROED[index] = torch.zeros(3, dtype=torch.int64, device=device)
    return _ZEROED[index]


def _event_ring(device: torch.device) -> torch.Tensor:
    index = _device_index(device)
    if index not in _EVENTS:
        _EVENTS[index] = torch.zeros(EVENT_CAPACITY * EVENT_FIELDS, dtype=torch.int32, device=device)
    return _EVENTS[index]


def non_finite_zeroed(device: torch.device) -> tuple[int, int]:
    """Block-output values the HC combine kernels have zeroed on this device since startup, as
    (in real token rows, in padding rows); a row is padding when its KV slot is PAD_SLOT_ID."""
    real, padding, _ = _zeroed_counter(device).tolist()
    return real, padding


def non_finite_events(device: torch.device) -> list[dict[str, int]]:
    """Real-token zeroing events recorded since the last call: the HC module that consumed the bad
    block output (layers.N.attn_hyper_connection consumes layer N-1's MLP output,
    layers.N.mlp_hyper_connection consumes layer N's attention output), the row, the batch's row
    count and how many values it lost. Padding rows are counted but not recorded. Only the first
    EVENT_CAPACITY events are kept."""
    index = _device_index(device)
    recorded = min(int(_zeroed_counter(device)[2].item()), EVENT_CAPACITY)
    start = _EVENTS_READ.get(index, 0)
    _EVENTS_READ[index] = recorded
    if recorded <= start:
        return []
    rows = _event_ring(device).view(EVENT_CAPACITY, EVENT_FIELDS)[start:recorded].tolist()
    return [{"site": _site_name(site), "row": row, "rows": batch, "bad": bad} for site, row, batch, bad in rows]


def register_site(name: str) -> int:
    """Number an HC module for event records; every rank builds the model in the same order, so
    the numbers agree across ranks."""
    _SITES.append(name)
    return len(_SITES) - 1


def _site_name(site: int) -> str:
    return _SITES[site] if 0 <= site < len(_SITES) else "unlabelled"


def _token_slots(rows: int) -> torch.Tensor | None:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    mappings = get_forward_context().slot_mapping
    if isinstance(mappings, list):
        mappings = mappings[0] if mappings else {}
    for slots in mappings.values():
        if slots.ndim == 1 and slots.numel() >= rows:
            return slots
    return None


@triton.jit
def _zero_non_finite(x, zeroed_ptr, slots_ptr, events_ptr, site, rows, row, count, HAS_SLOTS: tl.constexpr,
                     EVENT_CAPACITY: tl.constexpr, EVENT_FIELDS: tl.constexpr):
    finite = (x == x) & (tl.abs(x) < float("inf"))
    if count:
        bad = tl.sum(tl.reshape((~finite).to(tl.int64), (x.numel,)), axis=0)
        if bad > 0:
            padding = 0
            if HAS_SLOTS:
                padding = (tl.load(slots_ptr + row) < 0).to(tl.int32)
            tl.atomic_add(zeroed_ptr + padding, bad)
            if padding == 0:
                slot = tl.atomic_add(zeroed_ptr + 2, 1)
                if slot < EVENT_CAPACITY:
                    base = events_ptr + slot * EVENT_FIELDS
                    tl.store(base, site)
                    tl.store(base + 1, row)
                    tl.store(base + 2, rows)
                    tl.store(base + 3, bad.to(tl.int32))
    return tl.where(finite, x, 0.0)


@triton.jit
def _hc_combine_kernel(
    zeroed_ptr,
    slots_ptr,
    events_ptr,
    site,
    rows,
    block_ptr,
    res_ptr,
    inj_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    EVENT_CAPACITY: tl.constexpr,
    EVENT_FIELDS: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    block = _zero_non_finite(block.to(tl.float32), zeroed_ptr, slots_ptr, events_ptr, site, rows, row, True,
                             HAS_SLOTS, EVENT_CAPACITY, EVENT_FIELDS)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences.
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    out = res.to(tl.float32) + block.to(tl.float32)[None, :] * inj[:, None]

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def _hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
    site: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    zeroed = _zeroed_counter(block_output.device)
    slots = _token_slots(N)
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        zeroed,
        zeroed if slots is None else slots,
        _event_ring(block_output.device),
        site,
        N,
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
        HAS_SLOTS=slots is not None,
        EVENT_CAPACITY=EVENT_CAPACITY,
        EVENT_FIELDS=EVENT_FIELDS,
    )
    return out


@triton.jit
def _hc_combine_norm_kernel(
    zeroed_ptr,
    slots_ptr,
    events_ptr,
    site,
    rows,
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    EVENT_CAPACITY: tl.constexpr,
    EVENT_FIELDS: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    row = tl.program_id(0)
    stream = tl.program_id(1)
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    block = _zero_non_finite(block.to(tl.float32), zeroed_ptr, slots_ptr, events_ptr, site, rows, row,
                             stream == 0, HAS_SLOTS, EVENT_CAPACITY, EVENT_FIELDS)
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    # Keep the two-axis reduction: flattening the padded tile is ~40% slower
    # at decode sizes.
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    # Loading the weight earlier helps decode but keeps the tile live across
    # the reduction and regresses larger batches, so defer it to the norm.
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def _hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    site: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    zeroed = _zeroed_counter(block_output.device)
    slots = _token_slots(N)
    _hc_combine_norm_kernel[(N, hc_count)](
        zeroed,
        zeroed if slots is None else slots,
        _event_ring(block_output.device),
        site,
        N,
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
        HAS_SLOTS=slots is not None,
        EVENT_CAPACITY=EVENT_CAPACITY,
        EVENT_FIELDS=EVENT_FIELDS,
    )
    return out, y


def _same_shape_fake(x: torch.Tensor, *args) -> torch.Tensor:
    return x.new_empty(x.shape)


def _hc_gate_mix_fake(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    del gate
    return x.new_empty((x.shape[0], x.shape[1] // hc_count))


def _hc_combine_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
    site: int,
) -> torch.Tensor:
    del block_output, injection_logits, hc_count, site
    return residual.new_empty(residual.shape)


def _hc_combine_norm_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    site: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, injection_logits, norm_weight, eps, hc_count, site
    return residual.new_empty(residual.shape), residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="qwen4_exp_grouped_gemma_rmsnorm",
    op_func=_grouped_gemma_rmsnorm,
    fake_impl=_same_shape_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_silu",
    op_func=_hc_silu,
    fake_impl=_same_shape_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_gate_mix",
    op_func=_hc_gate_mix,
    fake_impl=_hc_gate_mix_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_up_gate_mix",
    op_func=_hc_up_gate_mix,
    fake_impl=_hc_up_gate_mix_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_combine",
    op_func=_hc_combine,
    fake_impl=_hc_combine_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_combine_norm",
    op_func=_hc_combine_norm,
    fake_impl=_hc_combine_norm_fake,
)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_grouped_gemma_rmsnorm(x, weight, eps, num_groups)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_silu(x, hc_count)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, hc_count)


def hc_up_gate_mix(
    lora: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_up_gate_mix(lora, w_up, xn, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
    site: int = -1,
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_combine(
        residual, block_output, injection_logits, hc_count, site
    )


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    site: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.qwen4_exp_hc_combine_norm(
        residual,
        block_output,
        injection_logits,
        norm_weight,
        eps,
        hc_count,
        site,
    )


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "hc_up_gate_mix",
    "register_site",
]
