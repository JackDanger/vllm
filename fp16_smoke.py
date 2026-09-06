import time
from vllm import LLM, SamplingParams

def main():
    llm = LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
              max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
              gpu_memory_utilization=0.965, enforce_eager=True, dtype="float16",
              limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    t = time.time(); o = llm.generate(["Write a Python function that returns the nth Fibonacci number."], sp)
    dt = time.time() - t; txt = o[0].outputs[0].text; n = len(o[0].outputs[0].token_ids)
    print("FP16 SINGLE: %d tok in %.1fs = %.2f tok/s" % (n, dt, n / dt), flush=True)
    print("TEXT_START>>>", flush=True); print(txt[:400], flush=True); print("<<<TEXT_END", flush=True)

if __name__ == "__main__":
    main()
