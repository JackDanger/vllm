from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
import torch
print("get_min_capability:", AutoAWQConfig.get_min_capability())
print("get_supported_act_dtypes:", AutoAWQConfig.get_supported_act_dtypes())
assert AutoAWQConfig.get_min_capability() == 60, "expected 60 on gfx906"
assert torch.float32 in AutoAWQConfig.get_supported_act_dtypes(), "expected fp32"
print("=== AWQ gfx906 capability injection VERIFIED ===")
