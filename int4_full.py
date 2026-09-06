import time
from vllm import LLM, SamplingParams
def main():
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=16,
            gpu_memory_utilization=0.965, enforce_eager=True, dtype="float16",
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    sp=SamplingParams(temperature=0.6, top_p=0.95, max_tokens=160)
    p="Explain step by step how to implement an LRU cache in Python, then give the code."
    t=time.time(); o=llm.generate([p],sp); dt=time.time()-t
    n=len(o[0].outputs[0].token_ids)
    print("INT4 SINGLE: %d tok %.1fs = %.2f tok/s"%(n,dt,n/dt), flush=True)
    print("COHERENT>>>", o[0].outputs[0].text[:300].replace(chr(10)," "), flush=True)
    print("DONE", flush=True)
if __name__=="__main__": main()
