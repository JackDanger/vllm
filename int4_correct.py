import torch
import vllm._custom_ops as ops
torch.cuda.set_device(0); torch.manual_seed(0)
M,K,N,g=4,512,256,128
x=torch.randn(M,K,device="cuda",dtype=torch.float16)
W=torch.randn(N,K,device="cuda",dtype=torch.float16)*0.05
ref=torch.nn.functional.linear(x,W)
Bt=W.t().contiguous()  # [K,N]
ng=K//g

def build(zero_off):
    scales=torch.empty(ng,N,device="cuda",dtype=torch.float16)
    zeros=torch.empty(ng,N,device="cuda",dtype=torch.int32)
    qint=torch.empty(K,N,device="cuda",dtype=torch.int32)
    for gi in range(ng):
        blk=Bt[gi*g:(gi+1)*g]
        mn=blk.min(0).values; mx=blk.max(0).values
        s=((mx-mn)/15).clamp(min=1e-6); z=torch.round(-mn/s)
        q=torch.round(blk/s+z).clamp(0,15)
        qint[gi*g:(gi+1)*g]=q.to(torch.int32); scales[gi]=s.to(torch.float16)
        zeros[gi]=(z+zero_off).clamp(0,15).to(torch.int32)
    qweight=torch.zeros(K//8,N,device="cuda",dtype=torch.int32)
    for r in range(K//8):
        for i in range(8): qweight[r]|=(qint[r*8+i]&0xF)<<(4*i)
    qzeros=torch.zeros(ng,N//8,device="cuda",dtype=torch.int32)
    for c in range(N//8):
        for i in range(8): qzeros[:,c]|=(zeros[:,c*8+i]&0xF)<<(4*i)
    return qweight,qzeros,scales

gidx=torch.arange(K,device="cuda",dtype=torch.int32)//g
for zoff in (0,-1,1):
    qw,qz,sc=build(zoff)
    for ex in (True,False):
        for v2 in (True,False):
            try:
                out=ops.gptq_gemm(x,qw.clone(),qz,sc,gidx,ex,v2,4)
                err=(out-ref).abs().mean().item()/ref.abs().mean().item()
                tag="  <== GOOD" if err<0.1 else ""
                print("zoff=%2d exllama=%d v2=%d  rel_L1=%.4f%s"%(zoff,ex,v2,err,tag))
            except Exception as e:
                print("zoff=%2d exllama=%d v2=%d  FAIL %s"%(zoff,ex,v2,str(e)[:50]))
