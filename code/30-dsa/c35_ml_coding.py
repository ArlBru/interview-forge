# The ML coding round: classics you may be asked to write from scratch
import numpy as np
rng = np.random.default_rng(35)

def softmax_cross_entropy(logits, y):
    """Numerically stable: subtract the row max, use log-sum-exp."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(y)), y].mean()

def kmeans(X, k, iters=50, seed=0):
    r = np.random.default_rng(seed)
    C = [X[r.integers(len(X))]]                                                 # k-means++ init:
    for _ in range(k - 1):                                                     # far points are likelier
        d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[r.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        labels = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)       # assign
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
        if np.allclose(new, C): break                                          # converged
        C = new                                                                # update
    return C, labels

def reservoir_sample(stream, k, seed=0):
    """Uniform sample of k items from a stream of unknown length, O(k) memory."""
    r = np.random.default_rng(seed); out = []
    for i, x in enumerate(stream):
        if i < k: out.append(x)
        elif (j := r.integers(0, i + 1)) < k: out[j] = x
    return out

def roc_auc(y, s):
    """P(score of a random positive > random negative), ties count half. O(n log n) via ranks."""
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                                     # average tied ranks
        m = s == v; ranks[m] = ranks[m].mean()
    pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

print("CE with logits of 1000, no overflow:", abs(round(softmax_cross_entropy(np.array([[1000., 0.], [0., 1000.]]), np.array([0, 1])), 6)))
X = np.vstack([rng.normal(c, 0.3, (50, 2)) for c in [(0, 0), (3, 3), (0, 3)]])
C, _ = kmeans(X, 3); print("k-means centres:", np.round(C[np.argsort(C[:, 0] + C[:, 1])], 1).tolist())
print("reservoir of 5 from 1..1,000,000:", reservoir_sample(range(1, 1_000_001), 5))
y = rng.integers(0, 2, 2000); s = y + rng.normal(0, 1, 2000)
from sklearn.metrics import roc_auc_score
print(f"ROC-AUC mine {roc_auc(y, s):.4f}  sklearn {roc_auc_score(y, s):.4f}")
