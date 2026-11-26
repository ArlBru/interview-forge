# ML coding gym, language models: the small pieces inside every LLM stack
import math
from collections import Counter
import numpy as np

def tf_idf(docs):
    toks = [d.lower().split() for d in docs]; vocab = sorted({w for t in toks for w in t})
    df = Counter(w for t in toks for w in set(t)); N = len(docs)
    M = np.array([[Counter(t)[w] / len(t) * math.log((1 + N) / (1 + df[w]) + 1) for w in vocab] for t in toks])
    return M / np.linalg.norm(M, axis=1, keepdims=True), vocab

def bpe_learn(words, merges):
    """Byte-pair encoding: repeatedly merge the most frequent adjacent pair."""
    corpus = Counter(tuple(w) + ("</w>",) for w in words); rules = []
    for _ in range(merges):
        pairs = Counter()
        for sym, f in corpus.items():
            for a, b in zip(sym, sym[1:]): pairs[a, b] += f
        if not pairs: break
        best = max(pairs, key=pairs.get); rules.append(best); new = Counter()
        for sym, f in corpus.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best: out.append(sym[i] + sym[i + 1]); i += 2
                else: out.append(sym[i]); i += 1
            new[tuple(out)] += f
        corpus = new
    return rules, corpus

def sinusoidal_pe(n_pos, d):
    pos, i = np.arange(n_pos)[:, None], np.arange(d // 2)[None]
    ang = pos / 10_000 ** (2 * i / d)
    pe = np.zeros((n_pos, d)); pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe

class KVCache:
    """Append-only per layer: each new token adds one K and one V row, nothing is recomputed."""
    def __init__(self): self.K, self.V = [], []
    def step(self, q, k, v):
        self.K.append(k); self.V.append(v); K, V = np.array(self.K), np.array(self.V)
        s = K @ q / math.sqrt(len(q)); w = np.exp(s - s.max()); w /= w.sum()
        return w @ V                              # attention of the newest token over all cached ones

def pad_batch(seqs, pad_id=0):
    L = max(map(len, seqs))
    ids = np.array([s + [pad_id] * (L - len(s)) for s in seqs])
    mask = np.array([[1] * len(s) + [0] * (L - len(s)) for s in seqs])   # 0 = ignore in attention and loss
    return ids, mask

M, vocab = tf_idf(["flood damage to kitchen", "fire damage to kitchen", "flood in basement"])
assert M[0] @ M[2] > 0 and np.isclose(M[0] @ M[0], 1.0)
rules, corpus = bpe_learn(["low", "lower", "lowest", "low", "newest", "widest"], 4)
print("BPE merges:", rules)
pe = sinusoidal_pe(50, 16); assert pe.shape == (50, 16) and np.allclose(pe[0, 1::2], 1)
cache, rng = KVCache(), np.random.default_rng(45)
for t in range(5): out = cache.step(*rng.normal(size=(3, 8)))
assert len(cache.K) == 5 and out.shape == (8,)
ids, mask = pad_batch([[5, 6, 7], [8]]); assert ids.tolist() == [[5, 6, 7], [8, 0, 0]] and mask.sum() == 4
print("language-model gym: 5 implementations, all tests pass")
