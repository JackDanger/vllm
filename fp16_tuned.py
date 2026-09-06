import time
from vllm import LLM, SamplingParams

def single(llm, mt=128):
    sp = SamplingParams(temperature=0.0, max_tokens=mt)
    t=time.time(); o=llm.generate(["Write a Python function that returns the nth Fibonacci number."], sp)
    dt=time.time()-t; n=len(o[0].outputs[0].token_ids); return n,dt

def batch(llm, bs=16, mt=128):
    ps=["Write Python example %d with a docstring."%i for i in range(bs)]
    t=time.time(); outs=llm.generate(ps, SamplingParams(temperature=0.0,max_tokens=mt))
    dt=time.time()-t; tot=sum(len(x.outputs[0].token_ids) for x in outs); return tot,dt

def main():
    llm = LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
              max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
              gpu_memory_utilization=0.965, enforce_eager=True, dtype="float16",
              limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    print("--- tuning pass (discard) ---", flush=True)
    single(llm); batch(llm)
    print("--- measured pass (tuned) ---", flush=True)
    n,dt=single(llm); print("SINGLE: %d tok %.1fs = %.2f tok/s (%.1f ms/tok)"%(n,dt,n/dt,dt/n*1000), flush=True)
    tot,dt=batch(llm); print("BATCH16: %d tok %.1fs = AGG %.1f tok/s (%.2f/stream)"%(tot,dt,tot/dt,tot/dt/16), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
