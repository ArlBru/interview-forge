# Debugging a RAG regression: follow the gold chunk through every stage
from collections import Counter
import numpy as np
rng = np.random.default_rng(18)
STAGES = ["retrieved@30", "reranked@5", "in_prompt", "cited"]

def trace(golden, run):
    """For each question with a known gold chunk, record the last stage it survived."""
    survived = Counter()
    for q, gold in golden:
        out = run(q)
        for stage in STAGES:
            if gold not in out[stage]:
                break
            survived[stage] += 1
    return {s: survived[s] / len(golden) for s in STAGES}

def make_run(n_near_duplicates):
    """Simulated pipeline. After the new upload, superseded copies of old documents
    score almost as high as the gold chunk and crowd the reranker's top 5."""
    def run(q):
        gold = f"gold-{q}"
        pool = [f"noise-{q}-{i}" for i in range(40)]
        pool.insert(min(int(rng.geometric(0.4)) - 1, 39), gold)
        dupes = [f"dup-{q}-{i}" for i in range(n_near_duplicates)]
        retrieved = (dupes + pool)[:30]
        reranked = sorted(retrieved, key=lambda c: (not c.startswith(("gold", "dup")), rng.random()))[:5]
        prompt = reranked[:4]                         # context budget trims one more
        cited = [c for c in prompt if c == gold or rng.random() < 0.1]
        return dict(zip(STAGES, [retrieved, reranked, prompt, cited]))
    return run

golden = [(i, f"gold-{i}") for i in range(300)]
before, after = trace(golden, make_run(0)), trace(golden, make_run(6))
print(f"{'stage':>14}  before   after")
flagged = False
for s in STAGES:
    flag = not flagged and before[s] - after[s] > 0.2
    flagged |= flag
    print(f"{s:>14}  {before[s]:6.1%}  {after[s]:6.1%}{'  <- look here first' if flag else ''}")

def psi(expected, actual, bins=10):
    """Population Stability Index: > 0.25 is a significant shift."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected) + 1e-6
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

top1_last_month = rng.beta(8, 3, 2_000)          # top-1 retrieval similarity, logged daily
top1_this_week = rng.beta(6, 4, 2_000)
print(f"PSI of top-1 retrieval score: {psi(top1_last_month, top1_this_week):.2f}")

chunks = [{"embed_model": "e5-large-v2"}] * 900 + [{"embed_model": "bge-m3"}] * 100
print("embedding models in one index:", Counter(c["embed_model"] for c in chunks))
