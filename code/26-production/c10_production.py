# Chapter 10: INT8 quantisation from first principles, and the batching trade-off
import time
import numpy as np
rng = np.random.default_rng(10)
W = rng.normal(0, 0.05, size=(512, 512)).astype(np.float32)
x = rng.normal(size=(512,)).astype(np.float32)

# Symmetric per-tensor quantisation: W ≈ scale * q, q in [-127, 127]
scale = np.abs(W).max() / 127
Wq = np.round(W / scale).astype(np.int8)
err = np.abs(W @ x - scale * (Wq.astype(np.float32) @ x)).max()
print(f"memory {W.nbytes/1e6:.2f} MB -> {Wq.nbytes/1e6:.2f} MB, max output error {err:.4f}")

# Batching: one big matmul beats many small ones (throughput), but requests wait (latency)
def bench(batch, reps=200):
    X = rng.normal(size=(batch, 512)).astype(np.float32)
    t = time.perf_counter()
    for _ in range(reps): X @ W
    return (time.perf_counter() - t) / reps
for b in [1, 8, 64, 256]:
    t = bench(b)
    print(f"batch {b:>3}: {t*1e3:6.3f} ms/batch  {b/t:>10,.0f} items/s")

# Little's law: requests in flight L = arrival rate λ × time in system W
lam, w = 2_000, 0.025          # 2,000 req/s at 25 ms each
print(f"concurrency needed: {lam * w:.0f} requests in flight")
