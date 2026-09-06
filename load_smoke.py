import time
from vllm import LLM, SamplingParams

def main():
    t0=time.time()
    llm = LLM(
        model="/models/Qwen3.8-Flash-Next-AWQ-INT4",
        tensor_parallel_size=4,
        max_model_len=4096,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.965,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_num_seqs=16,
        trust_remote_code=True,
    )
    print("LOAD_OK secs", round(time.time()-t0), flush=True)
    sp=SamplingParams(temperature=0.6, top_p=0.95, max_tokens=64)
    t1=time.time()
    out=llm.generate(["Write a Python function for the nth Fibonacci number, iterative. Just code."], sp)
    dt=time.time()-t1
    o=out[0].outputs[0]
    print("GEN_OK tok", len(o.token_ids), "secs", round(dt,1), "tok_s", round(len(o.token_ids)/dt,1), flush=True)
    print("=== OUTPUT ===", flush=True)
    print(o.text[:400], flush=True)

if __name__ == "__main__":
    main()
