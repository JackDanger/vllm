import time
from vllm import LLM, SamplingParams
PROMPTS = [
    "Write a Python function to merge two sorted linked lists.",
    "Explain in a paragraph why the sky is blue.",
    "Who was the 16th president of the United States and what is he known for?",
    "Compute the derivative of f(x)=x^3*sin(x) and show the steps.",
    "Write a haiku about autumn, then a limerick about a cat.",
]
def main():
    llm=LLM(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=4,
            gpu_memory_utilization=0.965, enforce_eager=True, dtype="float16",
            speculative_config={"method":"qwen4_exp_mtp","num_speculative_tokens":3,
                                "model":"/models/Qwen3.8-Flash-Next-AWQ-INT4"},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    print("LOAD_OK", flush=True)
    llm.generate(["warmup"],SamplingParams(temperature=0.0,max_tokens=4))
    sp=SamplingParams(temperature=0.0,max_tokens=160)
    tot_tok=0.0; tot_s=0.0
    for i,p in enumerate(PROMPTS):
        t=time.time(); o=llm.generate([p],sp); dt=time.time()-t
        n=len(o[0].outputs[0].token_ids); tot_tok+=n; tot_s+=dt
        print("P%d: %d tok %.1fs = %.2f tok/s"%(i,n,dt,n/dt), flush=True)
    print("MTP k=3 REALISTIC AVG: %.2f tok/s (%d tok / %.1fs)"%(tot_tok/tot_s,tot_tok,tot_s), flush=True)
    print("DONE", flush=True)
if __name__=="__main__": main()
