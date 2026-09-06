import time
from vllm import LLM, SamplingParams

def single(llm, mt=128):
    t=time.time(); o=llm.generate(["Write a Python function that returns the nth Fibonacci number."],SamplingParams(temperature=0.0,max_tokens=mt))
    dt=time.time()-t; return len(o[0].outputs[0].token_ids),dt

def batch(llm,bs,mt=128):
    ps=["Write Python example %d with a docstring."%i for i in range(bs)]
    t=time.time(); outs=llm.generate(ps,SamplingParams(temperature=0.0,max_tokens=mt))
    dt=time.time()-t; return sum(len(x.outputs[0].token_ids) for x in outs),dt

def main():
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
            gpu_memory_utilization=0.965, enforce_eager=False, dtype="float16",
            compilation_config={"cudagraph_capture_sizes":[1,2,4,8,16]},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    single(llm); batch(llm,16)  # warm/capture
    n,dt=single(llm); print("SINGLE: %d tok %.1fs = %.2f tok/s (%.1f ms/tok)"%(n,dt,n/dt,dt/n*1000), flush=True)
    for bs in (8,16):
        tot,dt=batch(llm,bs); print("BATCH%d: %d tok %.1fs = AGG %.1f tok/s (%.2f/stream)"%(bs,tot,dt,tot/dt,tot/dt/bs), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
