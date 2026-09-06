import os
import torch
from vllm.model_executor.layers.linear import LinearMethodBase, UnquantizedLinearMethod
import vllm._custom_ops as ops

GROUP = 128


def gfx906_int4_linear_enabled() -> bool:
    return os.environ.get("VLLM_GFX906_INT4_LINEAR", "0") == "1"


def _quantizable(input_size_per_partition: int, output_size_per_partition: int) -> bool:
    return (
        input_size_per_partition % GROUP == 0
        and input_size_per_partition % 8 == 0
        and output_size_per_partition % 8 == 0
        and input_size_per_partition >= 512
        and output_size_per_partition >= 512
    )


class GPTQInt4OnLoadLinearMethod(LinearMethodBase):
    """Quantize an otherwise-unquantized Linear to GPTQ int4 at load and run it
    through the gfx906 gptq_gemm kernel (use_exllama=False, v2 format).
    Validated convention: rel_L1 ~0.098 vs fp16 for group-128 RTN."""

    def __init__(self):
        self._fallback = UnquantizedLinearMethod()

    def create_weights(self, layer, input_size_per_partition,
                       output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        osp = sum(output_partition_sizes)
        layer._gfx906_int4 = _quantizable(input_size_per_partition, osp)
        self._fallback.create_weights(
            layer, input_size_per_partition, output_partition_sizes,
            input_size, output_size, params_dtype, **extra_weight_attrs)

    def _pack(self, W):
        Bt = W.t().contiguous().to(torch.float32)
        K, N = Bt.shape
        ng = K // GROUP
        blk = Bt.view(ng, GROUP, N)
        mn = blk.min(1).values
        mx = blk.max(1).values
        s = ((mx - mn) / 15).clamp(min=1e-6)
        z = torch.round(-mn / s)
        q = torch.round(blk / s.unsqueeze(1) + z.unsqueeze(1)).clamp(0, 15).to(torch.int32)
        qint = q.view(K, N)
        shifts = 4 * torch.arange(8, device=W.device, dtype=torch.int32)
        qweight = (qint.view(K // 8, 8, N) << shifts.view(1, 8, 1)).sum(1).to(torch.int32)
        zi = z.clamp(0, 15).to(torch.int32)
        qzeros = (zi.view(ng, N // 8, 8) << shifts.view(1, 1, 8)).sum(2).to(torch.int32)
        scales = s.to(torch.float16)
        g_idx = torch.arange(K, device=W.device, dtype=torch.int32) // GROUP
        return qweight, qzeros, scales, g_idx

    def process_weights_after_loading(self, layer):
        if not getattr(layer, "_gfx906_int4", False):
            return
        W = layer.weight.data
        qweight, qzeros, scales, g_idx = self._pack(W)
        del layer.weight
        layer.register_buffer("qweight", qweight)
        layer.register_buffer("qzeros", qzeros)
        layer.register_buffer("scales", scales)
        layer.register_buffer("g_idx", g_idx)

    def apply(self, layer, x, bias=None):
        if not getattr(layer, "_gfx906_int4", False):
            return self._fallback.apply(layer, x, bias)
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if x2.dtype != torch.float16:
            x2 = x2.to(torch.float16)
        out = ops.gptq_gemm(x2, layer.qweight, layer.qzeros, layer.scales,
                            layer.g_idx, False, True, 4)
        out = out.reshape(*shp[:-1], out.shape[-1])
        if bias is not None:
            out = out + bias
        return out.to(x.dtype)
