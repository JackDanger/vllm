import importlib
mods = [
  "vllm",
  "vllm.platforms.rocm",
  "vllm._aiter_ops",
  "vllm.config.attention",
  "vllm.model_executor.layers.fused_moe.fused_moe",
  "vllm.model_executor.layers.fused_moe.config",
  "vllm.model_executor.layers.fused_moe.oracle.int_wna16",
  "vllm.model_executor.layers.quantization.auto_awq",
  "vllm.model_executor.layers.quantization.moe_wna16",
  "vllm.model_executor.layers.quantization.utils.fp8_utils",
  "vllm.model_executor.layers.utils",
  "vllm.model_executor.layers.sparse_attn_indexer",
  "vllm.v1.attention.backends.fa_utils",
]
for m in mods:
    importlib.import_module(m)
    print("OK", m)
print("=== ALL IMPORTS OK ===")
