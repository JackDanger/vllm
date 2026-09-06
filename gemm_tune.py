import torch, time, os
print("TUNABLE:", os.environ.get("PYTORCH_TUNABLEOP_ENABLED"))
def bench(dt, M, K, N, iters=50):
    a = torch.randn(M, K, device="cuda", dtype=dt); w = torch.randn(N, K, device="cuda", dtype=dt)
    for _ in range(20): torch.nn.functional.linear(a, w)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(iters): torch.nn.functional.linear(a, w)
    torch.cuda.synchronize(); return (time.time()-t)/iters*1e6
torch.cuda.set_device(0)
for M in (1, 16, 32):
    for K, N in ((8192,8192),(8192,4096),(8192,12288)):
        print("M=%2d K=%d N=%5d fp16=%.1fus" % (M,K,N, bench(torch.float16,M,K,N)), flush=True)
