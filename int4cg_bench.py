import time, os
from vllm import LLM, SamplingParams
def single(llm, mt=128):
    sp=SamplingParams(temperature=0.0, max_tokens=mt, ignore_eos=True)
    t=time.time(); o=llm.generate(["Write a Python function that returns the nth Fibonacci number."], sp)
    dt=time.time()-t; return len(o[0].outputs[0].token_ids), dt
def main():
    int4 = os.environ.get("VLLM_GFX906_INT4_LINEAR")=="1"
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=8,
            gpu_memory_utilization=0.965, enforce_eager=False, dtype="float16",
            compilation_config={"cudagraph_capture_sizes":[1,2,4,8]},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK int4=%s"%int4, flush=True)
    single(llm)  # warm
    for i in (1,2,3):
        n,dt=single(llm); print("%s+CG run%d: %d tok %.1fs = %.2f tok/s"%("int4" if int4 else "fp16",i,n,dt,n/dt), flush=True)
    print("DONE", flush=True)
if __name__=="__main__": main()
