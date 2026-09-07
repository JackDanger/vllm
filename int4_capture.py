import torch
import vllm._custom_ops as ops
torch.cuda.set_device(0); G=128
def pack(K,N):
    W=torch.randn(N,K,device="cuda",dtype=torch.float16)*0.05
    Bt=W.t().contiguous().to(torch.float32); ng=K//G
    blk=Bt.view(ng,G,N); mn=blk.min(1).values; mx=blk.max(1).values
    s=((mx-mn)/15).clamp(min=1e-6); z=torch.round(-mn/s)
    q=torch.round(blk/s.unsqueeze(1)+z.unsqueeze(1)).clamp(0,15).to(torch.int32).view(K,N)
    sh=4*torch.arange(8,device="cuda",dtype=torch.int32)
    qw=(q.view(K//8,8,N)<<sh.view(1,8,1)).sum(1).to(torch.int32)
    zi=z.clamp(0,15).to(torch.int32); qz=(zi.view(ng,N//8,8)<<sh.view(1,1,8)).sum(2).to(torch.int32)
    return qw,qz,s.to(torch.float16),torch.arange(K,device="cuda",dtype=torch.int32)//G

def cap_gptq(K,N):
    a=torch.randn(1,K,device="cuda",dtype=torch.float16)
    qw,qz,sc,gi=pack(K,N)
    for _ in range(3): ops.gptq_gemm(a,qw,qz,sc,gi,False,True,4)
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out=ops.gptq_gemm(a,qw,qz,sc,gi,False,True,4)
    g.replay(); torch.cuda.synchronize()
    return "gptq CAPTURE OK K=%d N=%d out=%s"%(K,N,tuple(out.shape))

def cap_linear(K,N):
    a=torch.randn(1,K,device="cuda",dtype=torch.float16); w=torch.randn(N,K,device="cuda",dtype=torch.float16)
    for _ in range(3): torch.nn.functional.linear(a,w)
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out=torch.nn.functional.linear(a,w)
    g.replay(); torch.cuda.synchronize()
    return "linear CAPTURE OK K=%d N=%d"%(K,N)

print("control:", cap_linear(2560,1792), flush=True)
for K,N in ((2560,1792),(1536,2560)):
    try:
        print(cap_gptq(K,N), flush=True)
    except Exception as e:
        print("gptq CAPTURE FAIL K=%d N=%d: %s"%(K,N,str(e)[:160]), flush=True)
print("MICROTEST DONE", flush=True)
