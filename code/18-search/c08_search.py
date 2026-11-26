# Chapter 8: two-tower retrieval with in-batch negatives, then top-k search
import numpy as np
rng = np.random.default_rng(8)
n_claims, d_in, d = 20_000, 32, 16
items = rng.normal(size=(n_claims, d_in))

W_q = rng.normal(size=(d_in, d)) / np.sqrt(d_in)   # query tower (one layer here)
W_i = rng.normal(size=(d_in, d)) / np.sqrt(d_in)   # item tower

def embed(x, W):
    e = x @ W
    return e / np.linalg.norm(e, axis=1, keepdims=True)   # unit vectors: dot = cosine

def in_batch_softmax_loss(q, i, tau=0.05):
    """Row b's positive is item b; the other items in the batch are its negatives."""
    logits = q @ i.T / tau
    logits -= logits.max(1, keepdims=True)
    log_p = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    return -np.mean(np.diag(log_p))

batch = rng.choice(n_claims, 256, replace=False)
queries = items[batch] + rng.normal(0, 0.3, size=(256, d_in))   # noisy "similar claim"
untrained = in_batch_softmax_loss(embed(queries, W_q), embed(items[batch], W_i))
aligned = in_batch_softmax_loss(embed(queries, W_i), embed(items[batch], W_i))
print(f"in-batch loss  untrained towers {untrained:.2f}   aligned towers {aligned:.2f}")

index = embed(items, W_i)                     # built offline, refreshed in batch
def top_k(query_vec, k=5):
    scores = index @ query_vec                # exact search; use HNSW/FAISS at scale
    top = np.argpartition(-scores, k)[:k]     # O(N) selection, not an O(N log N) sort
    return top[np.argsort(-scores[top])]

q = embed(items[[123]] + 0.05 * rng.normal(size=(1, d_in)), W_i)[0]
print("nearest claims to CLM-123:", top_k(q))
