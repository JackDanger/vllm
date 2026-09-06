import time
from vllm import LLM, SamplingParams

def single(llm, mt=128):
    sp=SamplingParams(temperature=0.0,max_tokens=mt)
    t=time.time(); o=llm.generate(["Write a Python function that returns the nth Fibonacci number."],sp)
    dt=time.time()-t; return len(o[0].outputs[0].token_ids),dt,o[0].outputs[0].text

def main():
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=4,
            gpu_memory_utilization=0.965, enforce_eager=False, dtype="float16",
            compilation_config={"cudagraph_capture_sizes":[1,2]},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK (cudagraph)", flush=True)
    single(llm)
    n,dt,txt=single(llm); print("SINGLE: %d tok %.1fs = %.2f tok/s (%.1f ms/tok)"%(n,dt,n/dt,dt/n*1000), flush=True)
    print("COHERENT>>>", txt[:150].replace(chr(10)," "), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
