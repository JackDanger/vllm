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
K,N=2560,2560
layers=[pack(K,N) for _ in range(48)]
a=torch.randn(1,K,device="cuda",dtype=torch.float16)
for _ in range(3):
    for qw,qz,sc,gi in layers[:2]: ops.gptq_gemm(a,qw,qz,sc,gi,False,True,4)
torch.cuda.synchronize()
print("free/total before capture:", [round(x/1e9,1) for x in torch.cuda.mem_get_info()], "GB", flush=True)
g=torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        acc=torch.zeros(1,N,device="cuda",dtype=torch.float16)
        for qw,qz,sc,gi in layers:
            acc=acc+ops.gptq_gemm(a,qw,qz,sc,gi,False,True,4)
    g.replay(); torch.cuda.synchronize()
    print("MANY-OP CAPTURE OK (48 gptq_gemm w/ temp_dq in one graph)", flush=True)
except Exception as e:
    print("MANY-OP CAPTURE FAIL:", str(e)[:200], flush=True)
print("DONE", flush=True)
