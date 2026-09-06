import time, os, glob, json
from vllm import LLM, SamplingParams

def main():
    llm = LLM(
        model="/models/Qwen3.8-Flash-Next-AWQ-INT4",
        tensor_parallel_size=4, max_model_len=2048, max_num_batched_tokens=2048,
        max_num_seqs=16, gpu_memory_utilization=0.965, enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True,
    )
    print("LOAD_OK", flush=True)
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=32)
    llm.generate(["Hello"], sp)  # warmup
    llm.start_profile()
    t=time.time()
    out = llm.generate(["Write a Python function for the nth Fibonacci number."], sp)
    dt=time.time()-t
    llm.stop_profile()
    o=out[0].outputs[0]
    print("GEN_OK tok", len(o.token_ids), "tok_s", round(len(o.token_ids)/dt,1), flush=True)
    time.sleep(5)
    # parse trace: sum GPU op durations by name
    import collections
    traces = sorted(glob.glob("/workspace/prof/*.json*"))
    print("traces:", traces[-1] if traces else "NONE", flush=True)
    if traces:
        import gzip
        f = gzip.open(traces[-1],"rt") if traces[-1].endswith(".gz") else open(traces[-1])
        data = json.load(f)
        dur = collections.Counter()
        for e in data.get("traceEvents", []):
            if e.get("cat") in ("kernel","gpu_op","Kernel") and "dur" in e:
                dur[e.get("name","?")[:60]] += e["dur"]
        print("=== TOP 20 GPU KERNELS by total us ===", flush=True)
        for name,us in dur.most_common(20):
            print(f"  {us/1000:9.1f}ms  {name}", flush=True)

if __name__ == "__main__":
    main()
