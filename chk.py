import torch, vllm
from vllm import _custom_ops  # trigger op registration
from vllm.platforms.rocm import on_gfx906, on_gfx1100
print("on_gfx906", on_gfx906(), "on_gfx1100", on_gfx1100())
print("has _rocm_C", hasattr(torch.ops, "_rocm_C"))
try: print("has moe_gptq_gemm_rdna3", hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna3"))
except Exception as e: print("err", e)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import rocm_moe_rdna
class WQ: num_bits=4
print("is_supported", rocm_moe_rdna.is_supported(WQ()))
