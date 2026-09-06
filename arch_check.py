from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
hits = [a for a in archs if "qwen4" in a.lower() or "flashnext" in a.lower() or "qwen3next" in a.lower() or "expfor" in a.lower()]
print("qwen4/next-related archs:", hits)
print("Qwen4ExpForConditionalGeneration registered:", "Qwen4ExpForConditionalGeneration" in archs)
