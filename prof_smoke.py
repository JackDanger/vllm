import time, os
from vllm import LLM, SamplingParams

def main():
    os.makedirs("/workspace/prof", exist_ok=True)
    llm = LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
              max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
              gpu_memory_utilization=0.965, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True,
              profiler_config={"profiler": "torch", "torch_profiler_dir": "/workspace/prof"})
    print("LOAD_OK", flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1)
    llm.generate(["Hello world, tell me about"], sp)  # warmup
    print("WARMUP_OK", flush=True)
    sp2 = SamplingParams(temperature=0.0, max_tokens=6)
    llm.start_profile()
    t = time.time(); o = llm.generate(["Hello world, tell me about"], sp2); dt = time.time() - t
    llm.stop_profile()
    n = len(o[0].outputs[0].token_ids)
    print("PROF: %d tok in %.2fs = %.1f ms/tok" % (n, dt, dt / n * 1000), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
