# Chapter 3: the gradient each loss sends back to the logit z, when the truth is y = 1
import numpy as np
sigmoid = lambda z: 1 / (1 + np.exp(-z))

print("   p     CE loss  CE grad   MSE loss  MSE grad")
for p in [0.001, 0.01, 0.1, 0.5, 0.9, 0.99]:
    ce_loss, ce_grad = -np.log(p), p - 1                  # dL/dz = p - y
    mse_loss = (1 - p) ** 2
    mse_grad = -2 * (1 - p) * p * (1 - p)                 # chain rule through sigmoid
    print(f"{p:6.3f}  {ce_loss:7.3f}  {ce_grad:7.3f}   {mse_loss:7.3f}  {mse_grad:8.4f}")

# Same model, same start, confidently wrong (z = -6). Train each loss for 50 steps.
for name in ["cross-entropy", "mse"]:
    z = -6.0
    for _ in range(50):
        p = sigmoid(z)
        grad = (p - 1) if name == "cross-entropy" else -2 * (1 - p) ** 2 * p
        z -= 1.0 * grad
    print(f"{name:>13}: p(y=1) after 50 steps = {sigmoid(z):.3f}")
