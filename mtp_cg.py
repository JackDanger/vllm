import time, sys
from vllm import LLM, SamplingParams
K=int(sys.argv[1]) if len(sys.argv)>1 else 2
EAGER = (sys.argv[2]=="eager") if len(sys.argv)>2 else False
def single(llm,mt=128):
    t=time.time(); o=llm.generate(["Write a Python function that returns the nth Fibonacci number."],SamplingParams(temperature=0.0,max_tokens=mt))
    dt=time.time()-t; return len(o[0].outputs[0].token_ids),dt,o[0].outputs[0].text
def main():
    kw=dict(model="/models/Qwen3.8-Flash-Next-AWQ-INT4", tensor_parallel_size=4,
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=4,
            gpu_memory_utilization=0.965, dtype="float16",
            speculative_config={"method":"qwen4_exp_mtp","num_speculative_tokens":K,
                                "model":"/models/Qwen3.8-Flash-Next-AWQ-INT4"},
            limit_mm_per_prompt={"image":0,"video":0}, trust_remote_code=True)
    if EAGER: kw["enforce_eager"]=True
    else: kw["enforce_eager"]=False; kw["compilation_config"]={"cudagraph_capture_sizes":[1]}
    llm=LLM(**kw); print("LOAD_OK k=%d eager=%s"%(K,EAGER), flush=True)
    single(llm)
    for i in (1,2):
        n,dt,txt=single(llm); print("MTP k=%d %s run%d: %d tok %.1fs = %.2f tok/s"%(K,"eager" if EAGER else "cudagraph",i,n,dt,n/dt), flush=True)
    print("COHERENT>>>", txt[:120].replace(chr(10)," "), flush=True); print("DONE", flush=True)
if __name__=="__main__": main()
