# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from tests.models.mistral_large5.test_gfx906_decode_kernels import random_experts, relative_error
from vllm.model_executor.layers.gfx906_invariant_gemm import (
    DEFAULT_K_LAYOUT,
    LANES,
    invariant_gemm,
    invariant_gemm_with,
)
from vllm.models.mistral_large5.gfx906.bf16_gemv import bf16_linear
from vllm.models.mistral_large5.gfx906.invariant import layer_norm, ordered_sum, rms_norm, weighted_sum
from vllm.models.mistral_large5.gfx906.mxfp4_moe import mxfp4_latent_experts_decode

DEVICE = "cuda"
ROW = 77
NANO_SHAPES = [(3072, 3072), (4224, 3072), (384, 3072), (3072, 768), (3072, 1024), (1024, 3072), (3072, 384)]


def row_alone_and_among(fn, x: torch.Tensor) -> list[torch.Tensor]:
    return [
        fn(x[ROW:ROW + 1])[0],
        fn(x[ROW - 13:ROW - 13 + 256])[13],
        fn(x)[ROW],
    ]


def assert_one_row(outputs: list[torch.Tensor]) -> None:
    for other in outputs[1:]:
        assert torch.equal(other, outputs[0])


@pytest.mark.parametrize("shape", NANO_SHAPES)
def test_invariant_gemm_row_is_bit_identical_at_1_256_and_2048_rows(shape):
    torch.manual_seed(shape[0])
    weight = (torch.randn(*shape, device=DEVICE) * 0.02).half()
    x = torch.randn(2048, shape[1], device=DEVICE).half()
    outputs = row_alone_and_among(lambda rows: invariant_gemm(rows, weight, None), x)
    assert_one_row(outputs)
    assert relative_error(outputs[0], x[ROW].float() @ weight.float().t()) < 2e-3


@pytest.mark.parametrize("layout", [DEFAULT_K_LAYOUT, (1, 64, 1), (2, 16, 2), (4, 8, 2), (1, 16, 4)])
def test_invariant_gemm_tilings_of_one_k_layout_agree(layout):
    torch.manual_seed(1)
    n, k = 1024, 3072
    vec, wk, warps_k = layout
    lanes = LANES // wk
    weight = (torch.randn(n, k, device=DEVICE) * 0.02).half()
    x = torch.randn(64, k, device=DEVICE).half()
    results = []
    for tn, tm, wn, unroll, warps in [(1, 1, lanes, 1, warps_k), (2, 4, lanes, 2, 4 * warps_k),
                                      (4, 2, max(1, lanes // 2), 1, 2 * warps_k)]:
        wm = lanes // wn
        y = torch.empty(64, n, dtype=torch.float16, device=DEVICE)
        invariant_gemm_with(x, weight, None, y, layout, (tn, tm, wn, wm, unroll, warps))
        results.append(y)
    assert_one_row(results)


@pytest.mark.parametrize("shape", [(24 + 72, 3072), (512 + 768, 3072), (65536, 3072)])
def test_bf16_linear_row_is_bit_identical_at_1_256_and_2048_rows(shape):
    torch.manual_seed(2)
    weight = (torch.randn(*shape) * 0.02).to(torch.bfloat16).to(DEVICE)
    x = torch.randn(2048 if shape[0] < 65536 else 300, shape[1], device=DEVICE)
    if x.shape[0] < 2048:
        outputs = [bf16_linear(x[ROW:ROW + 1], weight)[0], bf16_linear(x[ROW - 13:ROW + 200], weight)[13],
                   bf16_linear(x, weight)[ROW]]
    else:
        outputs = row_alone_and_among(lambda rows: bf16_linear(rows, weight), x)
    assert_one_row(outputs)


def test_bf16_linear_row_is_bit_identical_for_every_decode_and_prefill_row_count():
    torch.manual_seed(5)
    weight = (torch.randn(512 + 768, 3072) * 0.02).to(torch.bfloat16).to(DEVICE)
    x = torch.randn(40, 3072, device=DEVICE)
    alone = bf16_linear(x[3:4], weight)[0]
    for rows in (2, 4, 5, 16, 17, 33, 40):
        assert torch.equal(bf16_linear(x[:rows], weight)[3], alone)
    assert relative_error(alone, x[3] @ weight.float().t()) < 1e-5


def test_norms_row_is_bit_identical_at_1_256_and_2048_rows():
    torch.manual_seed(3)
    x = torch.randn(2048, 3072, device=DEVICE) * 3
    weight, bias = torch.randn(3072, device=DEVICE), torch.randn(3072, device=DEVICE)
    rms = row_alone_and_among(lambda rows: rms_norm(rows, weight, 1e-5), x)
    assert_one_row(rms)
    assert relative_error(rms[0], x[ROW] * torch.rsqrt(x[ROW].square().mean() + 1e-5) * weight) < 1e-6
    ln = row_alone_and_among(lambda rows: layer_norm(rows, weight, bias, 1e-6), x)
    assert_one_row(ln)
    expected = torch.nn.functional.layer_norm(x[ROW:ROW + 1], (3072,), weight, bias, 1e-6)[0]
    assert relative_error(ln[0], expected) < 1e-6
    assert torch.equal(rms_norm(x.view(2048, 4, 768), None, 1e-5)[ROW], rms_norm(x[ROW].view(4, 768), None, 1e-5))


def test_ordered_and_weighted_sums_match_einsum():
    torch.manual_seed(4)
    streams = torch.randn(2048, 4, 3072, device=DEVICE)
    weights = torch.rand(4, device=DEVICE)
    read = row_alone_and_among(lambda rows: weighted_sum(weights, rows), streams)
    assert_one_row(read)
    assert relative_error(read[0], torch.einsum("s,sh->h", weights, streams[ROW])) < 1e-6
    assert relative_error(ordered_sum(streams), streams.sum(1)) < 1e-6


def test_mxfp4_experts_row_is_bit_identical_at_1_256_and_2048_rows():
    torch.manual_seed(5)
    experts, latent, intermediate, top_k = 64, 768, 1024, 10
    w1, w1_scale, w2, w2_scale = random_experts(experts, latent, intermediate)
    x = torch.randn(2048, latent, device=DEVICE).half()
    ids = torch.stack([torch.randperm(experts)[:top_k] for _ in range(2048)]).int().to(DEVICE)
    weights = torch.rand(2048, top_k, device=DEVICE)

    def experts_of(lo: int, hi: int) -> torch.Tensor:
        return mxfp4_latent_experts_decode(x[lo:hi], ids[lo:hi].contiguous(), weights[lo:hi].contiguous(),
                                           w1, w1_scale, w2, w2_scale, 16.0)

    assert_one_row([experts_of(ROW, ROW + 1)[0], experts_of(ROW - 13, ROW + 243)[13], experts_of(0, 2048)[ROW]])

