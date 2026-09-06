import time, os
from vllm import LLM, SamplingParams

def main():
    os.makedirs("/workspace/prof16", exist_ok=True)
    llm = LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
              max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
              gpu_memory_utilization=0.965, enforce_eager=True, dtype="float16",
              limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True,
              profiler_config={"profiler": "torch", "torch_profiler_dir": "/workspace/prof16"})
    print("LOAD_OK", flush=True)
    warm = SamplingParams(temperature=0.0, max_tokens=1)
    llm.generate(["Hello"], warm)
    # profile 6 decode steps
    sp = SamplingParams(temperature=0.0, max_tokens=6)
    llm.start_profile()
    llm.generate(["Hello world, tell me about"], sp); llm.stop_profile()
    print("PROFILED", flush=True)
    # clean single-stream latency
    sp1 = SamplingParams(temperature=0.0, max_tokens=128)
    t = time.time(); o = llm.generate(["Write a Python function that returns the nth Fibonacci number."], sp1)
    dt = time.time() - t; n = len(o[0].outputs[0].token_ids)
    print("SINGLE: %d tok %.1fs = %.2f tok/s  (%.1f ms/tok)" % (n, dt, n/dt, dt/n*1000), flush=True)
    # batch16 throughput
    ps = ["Write Python example %d with a docstring." % i for i in range(16)]
    t = time.time(); outs = llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=128))
    dt = time.time() - t; tot = sum(len(x.outputs[0].token_ids) for x in outs)
    print("BATCH16: %d tok %.1fs = AGG %.1f tok/s (%.2f/stream)" % (tot, dt, tot/dt, tot/dt/16), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
