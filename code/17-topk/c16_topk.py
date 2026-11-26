# Choosing Top-K from data: recall@k on a golden set, priced in tokens
import numpy as np
rng = np.random.default_rng(16)

# Rank of the correct chunk for 500 labelled questions (from your eval harness).
# Here: most land early, a long tail land late, some never retrieved (rank = inf).
ranks = np.where(rng.random(500) < 0.92, rng.geometric(0.35, 500), np.inf)

tokens_per_chunk, budget = 350, 6_000
print("  k   recall@k   context tokens   precision proxy (1/k)")
for k in [1, 3, 5, 8, 10, 15, 20, 30]:
    print(f"{k:3d}   {np.mean(ranks <= k):7.1%}   {k * tokens_per_chunk:14,}   {1 / k:8.2f}")

# Rule: smallest k reaching 95% of the best achievable recall, within the token budget
best = np.mean(ranks <= 30)
k_star = next(k for k in range(1, 31) if np.mean(ranks <= k) >= 0.95 * best)
print(f"k* = {k_star}  ({k_star * tokens_per_chunk:,} tokens, budget {budget:,})")
# Common pattern: retrieve 30-50 cheaply, rerank, pass k* to the LLM.
