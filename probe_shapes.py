import torch, itertools, sys
import vllm._custom_ops as ops
torch.cuda.set_device(0)
G=128
def pack(W):
    Bt=W.t().contiguous().to(torch.float32); K,N=Bt.shape; ng=K//G
    blk=Bt.view(ng,G,N); mn=blk.min(1).values; mx=blk.max(1).values
    s=((mx-mn)/15).clamp(min=1e-6); z=torch.round(-mn/s)
    q=torch.round(blk/s.unsqueeze(1)+z.unsqueeze(1)).clamp(0,15).to(torch.int32).view(K,N)
    sh=4*torch.arange(8,device=W.device,dtype=torch.int32)
    qw=(q.view(K//8,8,N)<<sh.view(1,8,1)).sum(1).to(torch.int32)
    zi=z.clamp(0,15).to(torch.int32)
    qz=(zi.view(ng,N//8,8)<<sh.view(1,1,8)).sum(2).to(torch.int32)
    return qw,qz,s.to(torch.float16),torch.arange(K,device=W.device,dtype=torch.int32)//G
Ks=[128,256,384,512,640,1536,2048,2560,6144]
Ns=[8,16,64,320,640,1280,1792,2048,2560,6144]
for K,N in itertools.product(Ks,Ns):
    if K%G or K%8 or N%8: continue
    print(f"TEST K={K} N={N}", flush=True)
    x=torch.randn(4,K,device="cuda",dtype=torch.float16); W=torch.randn(N,K,device="cuda",dtype=torch.float16)*0.05
    qw,qz,sc,gi=pack(W)
    out=ops.gptq_gemm(x,qw,qz,sc,gi,False,True,4); torch.cuda.synchronize()
    print(f"  OK K={K} N={N} out={tuple(out.shape)}", flush=True)
print("ALL DONE", flush=True)
