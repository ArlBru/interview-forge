# Epochs, batches, iterations, and what the learning rate does to gradient descent
import math
import numpy as np
rng = np.random.default_rng(49)
X = rng.normal(size=(10_000, 5)); w_true = np.array([2.0, -1.0, 0.5, 0.0, 3.0])
y = X @ w_true + rng.normal(0, 0.1, 10_000)

def train(lr, batch_size=256, epochs=5):
    w = np.zeros(5); n = len(y); iters = 0
    for epoch in range(epochs):                              # epoch = one full pass over the data
        order = rng.permutation(n)                           # reshuffle every epoch
        for start in range(0, n, batch_size):                # batch = the rows used for one update
            idx = order[start:start + batch_size]
            grad = 2 * X[idx].T @ (X[idx] @ w - y[idx]) / len(idx)
            w -= lr * grad; iters += 1                       # iteration = one parameter update
            if not np.isfinite(w).all(): return np.inf, iters
    return float(np.mean((X @ w - y) ** 2)), iters

print(f"10,000 rows / batch 256 = {math.ceil(10_000 / 256)} iterations per epoch")
for lr in [0.0005, 0.05, 1.2]:
    mse, iters = train(lr)
    verdict = ("diverged: steps overshoot and grow" if not np.isfinite(mse) or mse > 1e3
               else "too small: still far off" if mse > 1 else "converged")
    print(f"lr {lr:<6} after 5 epochs ({iters} iterations): MSE {mse:.3g}  -> {verdict}")
