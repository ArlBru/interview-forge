# Backpropagation by hand: a 2-layer network, the chain rule, and a numerical gradient check
import numpy as np
rng = np.random.default_rng(42)
X = rng.normal(size=(64, 3)); y = (X[:, 0] * X[:, 1] > 0).astype(float)    # a non-linear target

W1, b1 = rng.normal(0, 0.5, (3, 8)), np.zeros(8)
W2, b2 = rng.normal(0, 0.5, (8, 1)), np.zeros(1)

def forward(W1, b1, W2, b2):
    z1 = X @ W1 + b1; a1 = np.maximum(z1, 0)                  # linear -> ReLU
    z2 = a1 @ W2 + b2; p = 1 / (1 + np.exp(-z2[:, 0]))         # linear -> sigmoid
    loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return loss, (z1, a1, p)

def backward(cache):
    z1, a1, p = cache
    dz2 = (p - y)[:, None] / len(y)                           # ∂L/∂z2 = p − y  (chapter 3)
    dW2, db2 = a1.T @ dz2, dz2.sum(0)                         # ∂z2/∂W2 = a1
    da1 = dz2 @ W2.T                                          # send the error back through W2
    dz1 = da1 * (z1 > 0)                                      # ReLU passes gradient only where z1 > 0
    return X.T @ dz1, dz1.sum(0), dW2, db2

loss, cache = forward(W1, b1, W2, b2)
dW1 = backward(cache)[0]
eps, i, j = 1e-5, 1, 3                                         # check one weight numerically
Wp, Wm = W1.copy(), W1.copy(); Wp[i, j] += eps; Wm[i, j] -= eps
numeric = (forward(Wp, b1, W2, b2)[0] - forward(Wm, b1, W2, b2)[0]) / (2 * eps)
print(f"gradient check  backprop {dW1[i, j]:.6f}  numeric {numeric:.6f}")

for step in range(2001):                                       # gradient descent
    loss, cache = forward(W1, b1, W2, b2)
    g = backward(cache)
    W1, b1, W2, b2 = (w - 0.5 * gw for w, gw in zip((W1, b1, W2, b2), g))
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss:.3f}  train accuracy {np.mean((cache[2] > 0.5) == y):.2f}")
