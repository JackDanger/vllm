import torch, time
import vllm._custom_ops as ops
torch.cuda.set_device(0)
def fp16_lin(M,K,N,it=50):
    a=torch.randn(M,K,device="cuda",dtype=torch.float16); w=torch.randn(N,K,device="cuda",dtype=torch.float16)
    for _ in range(10): torch.nn.functional.linear(a,w)
    torch.cuda.synchronize(); t=time.time()
    for _ in range(it): torch.nn.functional.linear(a,w)
    torch.cuda.synchronize(); return (time.time()-t)/it*1e6

def gptq(M,K,N,it=50,exllama=True):
    g=128
    a=torch.randn(M,K,device="cuda",dtype=torch.float16)
    qw=torch.randint(-2**31,2**31,(K//8,N),device="cuda",dtype=torch.int32)
    qz=torch.randint(-2**31,2**31,(K//g,N//8),device="cuda",dtype=torch.int32)
    sc=torch.randn(K//g,N,device="cuda",dtype=torch.float16)
    gidx=torch.zeros(K,device="cuda",dtype=torch.int32)
    try:
        for _ in range(5): ops.gptq_gemm(a,qw,qz,sc,gidx,False,True,4)
        torch.cuda.synchronize(); t=time.time()
        for _ in range(it): ops.gptq_gemm(a,qw,qz,sc,gidx,False,True,4)
        torch.cuda.synchronize(); return (time.time()-t)/it*1e6
    except Exception as e:
        return "FAIL: "+str(e)[:90]

for M in (1,16):
    for K,N in ((8192,8192),(8192,4096)):
        f=fp16_lin(M,K,N); q=gptq(M,K,N)
        print("M=%2d K=%d N=%5d  fp16=%.1fus  gptq_int4=%s"%(M,K,N,f,("%.1fus"%q if isinstance(q,float) else q)), flush=True)
