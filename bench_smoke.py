import time
from vllm import LLM, SamplingParams

def main():
    llm = LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
              max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
              gpu_memory_utilization=0.965, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=128)
    t = time.time(); o = llm.generate(["Write a Python function for nth Fibonacci."], sp)
    dt = time.time() - t; n = len(o[0].outputs[0].token_ids)
    print("SINGLE: %d tok in %.1fs = %.1f tok/s" % (n, dt, n / dt), flush=True)
    prompts = ["Write a Python function example number %d with a docstring." % i for i in range(16)]
    t = time.time(); outs = llm.generate(prompts, sp)
    dt = time.time() - t; tot = sum(len(x.outputs[0].token_ids) for x in outs)
    print("BATCH16: %d tok in %.1fs = AGG %.1f tok/s (%.2f/stream)" % (tot, dt, tot / dt, tot / dt / 16), flush=True)

if __name__ == "__main__":
    main()
