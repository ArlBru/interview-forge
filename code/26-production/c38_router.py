# Model routing: send easy requests to a small model, escalate the hard ones. Check cost, p99, quality.
import numpy as np
rng = np.random.default_rng(38)
N = 20_000
difficulty = rng.beta(2, 5, N)                               # most requests are easy
MODELS = {  # cost per request (relative), latency (s) lognormal params, P(correct | difficulty)
    "small":    dict(cost=1,  lat=(np.log(0.35), 0.35), acc=lambda d: 0.98 - 0.9 * d ** 1.5),
    "frontier": dict(cost=15, lat=(np.log(1.00), 0.30), acc=lambda d: 0.98 - 0.15 * d)}

def run(policy):
    cost = lat = ok = 0; lats = []
    for d in difficulty:
        path = policy(d)
        c = l = 0; correct = False
        for name in path:                                      # a cascade may call several models
            m = MODELS[name]; c += m["cost"]; l += rng.lognormal(*m["lat"])
            correct = rng.random() < m["acc"](d)
            if name == "small" and len(path) > 1:              # an imperfect verifier decides
                accept = rng.random() < (0.92 if correct else 0.08)
                if accept: break                               # ...else escalate to frontier
        cost += c; lats.append(l); ok += correct
    return cost / N, np.percentile(lats, 99), ok / N

router_score = lambda d: d + rng.normal(0, 0.08)               # a learned difficulty classifier (noisy)
policies = {"always frontier": lambda d: ["frontier"],
            "always small":    lambda d: ["small"],
            "router (thr .45)": lambda d: ["small"] if router_score(d) < 0.45 else ["frontier"],
            "router (thr .25)": lambda d: ["small"] if router_score(d) < 0.25 else ["frontier"],
            "cascade":         lambda d: ["small", "frontier"] if router_score(d) < 0.45 else ["frontier"]}
base = None
for name, pol in policies.items():
    c, p99, q = run(pol); base = base or c
    print(f"{name:<17} cost {c:5.2f} ({1 - c / base:+.0%} saved)  p99 {p99:4.2f}s  quality {q:.1%}")
