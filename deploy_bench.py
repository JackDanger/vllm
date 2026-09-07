import time
from vllm import LLM, SamplingParams
def gen(llm, prompts, mt):
    sp=SamplingParams(temperature=0.0, max_tokens=mt, ignore_eos=True)
    t=time.time(); outs=llm.generate(prompts, sp); dt=time.time()-t
    tot=sum(len(o.outputs[0].token_ids) for o in outs); return tot,dt
def main():
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=16384, max_num_batched_tokens=2048, max_num_seqs=16,
            gpu_memory_utilization=0.965, enforce_eager=False, dtype="float16",
            compilation_config={"cudagraph_capture_sizes":[1,2,4,8,16]},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    P="Write a Python function that returns the nth Fibonacci number."
    gen(llm,[P],32)  # warm
    n,dt=gen(llm,[P],128); print("SINGLE: %.2f tok/s (%.1f ms/tok)"%(n/dt,dt/n*1000), flush=True)
    for bs in (8,16):
        tot,dt=gen(llm,[P+" v%d"%i for i in range(bs)],128); print("BATCH%d: AGG %.1f tok/s (%.2f/stream)"%(bs,tot/dt,tot/dt/bs), flush=True)
    print("DONE", flush=True)
if __name__=="__main__": main()
