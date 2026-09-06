import torch, time

def bench(dt, M, K, N, iters=50):
    a = torch.randn(M, K, device="cuda", dtype=dt)
    w = torch.randn(N, K, device="cuda", dtype=dt)
    for _ in range(10):
        torch.nn.functional.linear(a, w)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        torch.nn.functional.linear(a, w)
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1e6

torch.cuda.set_device(0)
print("shape             bf16(us)  fp16(us)  speedup")
for M in (1, 8, 16, 32):
    for K, N in ((8192, 8192), (8192, 4096), (8192, 12288)):
        b = bench(torch.bfloat16, M, K, N)
        f = bench(torch.float16, M, K, N)
        print("M=%2d K=%d N=%5d   %7.1f   %7.1f   %.2fx" % (M, K, N, b, f, b / f))
