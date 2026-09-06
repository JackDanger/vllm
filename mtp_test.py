import time
from vllm import LLM, SamplingParams
def main():
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=8,
            gpu_memory_utilization=0.95, enforce_eager=True, dtype="float16",
            speculative_config={"method":"qwen4_exp_mtp","num_speculative_tokens":2,
                                "model":"/models/Qwen3.8-Flash-Next-AWQ-INT4"},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    sp=SamplingParams(temperature=0.0,max_tokens=128)
    llm.generate(["Hello"],SamplingParams(temperature=0.0,max_tokens=4))
    t=time.time(); o=llm.generate(["Write a Python function that returns the nth Fibonacci number."],sp); dt=time.time()-t
    n=len(o[0].outputs[0].token_ids)
    print("MTP eager SINGLE: %d tok %.1fs = %.2f tok/s"%(n,dt,n/dt), flush=True)
    print("COHERENT>>>", o[0].outputs[0].text[:150].replace(chr(10)," "), flush=True)
    print("DONE", flush=True)
if __name__=="__main__": main()
