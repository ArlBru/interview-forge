# Fraud that fights back: graph signals, label delay, and evaluating a model that hides its own labels
import numpy as np
rng = np.random.default_rng(31)

# 1. GRAPH: accounts linked by shared cards/devices/IPs. Fraud rings share infrastructure.
def components(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]       # path halving
        return x
    for a, b in edges:
        parent[find(a)] = find(b)                              # union
    return np.array([find(i) for i in range(n)])

n = 10_000
edges = [(rng.integers(n), rng.integers(n)) for _ in range(3_000)]          # ordinary sharing
ring = rng.choice(n, 40, replace=False)
edges += [(ring[i], ring[(i + 1) % 40]) for i in range(40)]                 # a ring chained through shared devices
comp = components(n, edges)
size = np.bincount(comp)[comp]                                              # feature: cluster size
print(f"ring members' cluster size {np.median(size[ring]):.0f} vs typical {np.median(size):.0f}")

# 2. LABEL DELAY: chargebacks arrive weeks later. Recent data looks falsely clean.
true_rate = 0.01
days_since = np.arange(0, 120)
matured = 1 - np.exp(-days_since / 30)                                      # share of fraud reported by now
for d in (7, 30, 90):
    print(f"day {d:>2}: observed fraud rate {true_rate * matured[d]:.3%} (true {true_rate:.1%})")

# 3. SELECTIVE LABELS: blocked payments never get a label. Keep a small random holdout.
N = 200_000
score = rng.beta(1, 30, N)
fraud = rng.random(N) < score * 2                                           # truth (unknown in practice)
block = score > 0.12
explore = rng.random(N) < 0.02                                              # 2%: let through regardless
labelled = ~block | explore
w = np.where(block & explore, 1 / 0.02, 1.0)                               # inverse propensity weight
naive = fraud[labelled & ~block].mean()
ipw = np.sum(w[labelled] * fraud[labelled]) / np.sum(w[labelled])
print(f"fraud rate: naive on allowed {naive:.3%} | IPS-corrected {ipw:.3%} | truth {fraud.mean():.3%}")
