# Chapter 7: self-attention, then the same thing with W_Q = W_K = W_V
import numpy as np
rng = np.random.default_rng(7)
n, d = 6, 16
X = rng.normal(size=(n, d))                       # 6 token embeddings

def attention(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(K.shape[1])             # scaled dot-product scores
    A = np.exp(S - S.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)                   # row-wise softmax
    return A @ V, S, A

def report(name, S, A):
    self_wins = np.sum(A.argmax(1) == np.arange(n))
    print(f"{name:>9}: scores symmetric={np.allclose(S, S.T)}  "
          f"tokens attending most to themselves={self_wins}/{n}  "
          f"mean self-weight={np.diag(A).mean():.2f}")

Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
_, S, A = attention(X, Wq, Wk, Wv); report("separate", S, A)
W = rng.normal(size=(d, d)) / np.sqrt(d)
_, S, A = attention(X, W, W, W);   report("shared", S, A)

# Why: with one W, S = (XW)(XW)^T is a Gram matrix -> symmetric, PSD,
# and by Cauchy-Schwarz s_ij <= ||q_i|| ||q_j||, so the diagonal tends to win.
print("eigenvalues of shared S >= 0:", np.all(np.linalg.eigvalsh(S) > -1e-9))
