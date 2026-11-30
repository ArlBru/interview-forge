[← Chapter 25](25-memory.md) · [Contents](../README.md#chapters) · [Chapter 27 →](27-deploy.md)

# Chapter 26 · Fast, small and ready for month-end

*Asked in: AI Eng · Round 1 · Q8 · Apple · R1 · Q1 · Apple · R2 · Q4 · Apple · R3 · Q3*

> How do you optimize an ML model for production in terms of inference latency, throughput, memory usage, and scalability?

> How would you reduce LLM inference costs by 70% while maintaining quality? Design a model-routing architecture (small vs frontier) with P99 under 2 s and quality SLAs, and validate the routing policy.

> **📁 The case file · Chapter 26** · claims stage: **Run & improve**
>
> **The business problem:** At month-end the claims portal sends 2,000 requests a second and needs a response within a tenth of a second, while the AI bill keeps rising.
>
> **What this chapter builds:** Measures where the time goes, then speeds things up and cuts cost: grouping requests, reusing recent answers, using smaller and cheaper models where they're good enough, and sending only hard questions to the most expensive model.
>
> **Goes in → comes out:** A slow, expensive service → one that meets its speed target within budget
>
> **Why it matters to Bernoulli Re:** Peak periods are handled without delays, and running costs stay under control.
>
> **Next:** Chapter 27: launching and monitoring the model.
>
> **My update for the tech lead, in plain language:** *At month-end the system has to answer 2,000 requests a second, each within a tenth of a second. I measured where the time actually went before changing anything, then added caching, grouping of requests and a cheaper model for easy questions. Costs and response times are both within target now; the risk is a bigger peak than we've planned for, so I've kept spare capacity.*

The claims portal calls our models on every claim submission. At month-end that's 2,000 requests a second, with a 100 ms budget at p99. First rule: *measure before you optimise*. Profile end to end, because the model is often not the slow part. Feature fetching and network hops usually are.

![The London bus and the taxi rank](../art/production.svg)

> **The muse: The London bus and the taxi rank.** Stand at a London bus stop and you're watching batching. The bus waits for passengers and then moves eighty people for the price of one driver. The taxi leaves the moment you sit down, but moves one. Neither is better: the bus is throughput, the taxi is latency, and the timetable is the batching window.
>
> **The bridge.** Little's law is the queue at the stop: people waiting = arrival rate × time spent waiting. When buses arrive almost exactly as fast as people do (utilisation near 100%), the queue explodes. That's why you run at 70% and keep a spare bus at the depot for month-end.

### Four goals that pull against each other

- **Latency** is time per request. Report p50, p95 and p99, because users feel the tail.
- **Throughput** is requests per second per pound spent.
- **Memory** is weights, activations and caches (the KV cache for LLMs). It decides what hardware fits.
- **Scalability** means keeping all three as load grows: stateless replicas, autoscaling, load balancing.

| Layer   | Levers                                                                                                                                                  |
|---------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| Model   | Smaller architecture, distillation, pruning, quantisation (FP16/BF16, INT8, 4-bit for LLMs), fewer features                                             |
| Runtime | ONNX Runtime, TensorRT, torch.compile, fused kernels, Treelite or compiled GBDTs, FlashAttention                                                        |
| Serving | Dynamic batching, concurrency tuning, response and embedding caches, KV cache and continuous batching for LLMs, async I/O                               |
| System  | Horizontal autoscaling on QPS or queue depth, CPU vs GPU choice, model sharding, co-locating features with the model, precomputing offline what you can |

### The maths

    x ≈ s · q,   s = max|x| / 127,   q ∈ {−127 … 127}

*Symmetric INT8 quantisation: 4× less memory than float32, faster integer maths, with a small error you must measure.*

    L = λ · W   (Little's law, 1961)

*Requests in flight = arrival rate × time in system. At 2,000 req/s and 25 ms, you need capacity for 50 concurrent requests.*

> 🎛️ **Interactive figure:** Dynamic batching: throughput rises, latency pays for it. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#production).

### The code

```python
# Chapter 10: INT8 quantisation from first principles, and the batching trade-off
import time
import numpy as np
rng = np.random.default_rng(10)
W = rng.normal(0, 0.05, size=(512, 512)).astype(np.float32)
x = rng.normal(size=(512,)).astype(np.float32)

# Symmetric per-tensor quantisation: W ≈ scale * q, q in [-127, 127]
scale = np.abs(W).max() / 127
Wq = np.round(W / scale).astype(np.int8)
err = np.abs(W @ x - scale * (Wq.astype(np.float32) @ x)).max()
print(f"memory {W.nbytes/1e6:.2f} MB -> {Wq.nbytes/1e6:.2f} MB, max output error {err:.4f}")

# Batching: one big matmul beats many small ones (throughput), but requests wait (latency)
def bench(batch, reps=200):
    X = rng.normal(size=(batch, 512)).astype(np.float32)
    t = time.perf_counter()
    for _ in range(reps): X @ W
    return (time.perf_counter() - t) / reps
for b in [1, 8, 64, 256]:
    t = bench(b)
    print(f"batch {b:>3}: {t*1e3:6.3f} ms/batch  {b/t:>10,.0f} items/s")

# Little's law: requests in flight L = arrival rate λ × time in system W
lam, w = 2_000, 0.025          # 2,000 req/s at 25 ms each
print(f"concurrency needed: {lam * w:.0f} requests in flight")
```

📄 [`code/26-production/c10_production.py`](../code/26-production/c10_production.py). Output when run:

    memory 1.05 MB -> 0.26 MB, max output error 0.0404
    batch   1:  0.012 ms/batch      81,605 items/s
    batch   8:  0.093 ms/batch      85,848 items/s
    batch  64:  0.290 ms/batch     221,023 items/s
    batch 256:  1.000 ms/batch     255,986 items/s
    concurrency needed: 50 requests in flight

### Cutting LLM cost by 70% without losing quality

    cost = Σ_models share_m × (tokens_in × price_in + tokens_out × price_out)

*Attack every term: fewer calls (cache), cheaper models (routing), fewer input tokens (context), fewer output tokens (limits).*

- **Route:** most requests are easy. A small model handles them and the frontier model only the hard ones. That's usually the biggest lever.
- **Cache:** provider prompt caching for long fixed system prompts, exact and semantic answer caches, embedding caches.
- **Trim input:** rerank to fewer, better chunks (Chapter 17), compress history (Chapter 25), shorter instructions.
- **Trim output:** concise answers, max_tokens, structured outputs.
- **Batch and self-host:** batch APIs for offline jobs; a quantised open model fine-tuned or distilled for narrow, high-volume tasks.

### Designing and validating a router

- **Router:** a cheap classifier (or the small model's own confidence) predicts difficulty, using features like task type, length, retrieval scores and user tier. Optionally a *cascade*: the small model answers, a verifier checks, and failures escalate.
- **Latency SLO:** cascades add the small model's time to hard requests, so the p99 budget (here 2 s) limits how much cascading you can afford. Stream and set per-tier timeouts.
- **Validation:** replay logged traffic offline through each policy with quality labels (human or calibrated judge), plot cost against quality as the threshold moves, then shadow, then A/B with quality guardrails. Keep monitoring the escalation rate, quality per route and drift in the difficulty mix.

```python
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
```

📄 [`code/26-production/c38_router.py`](../code/26-production/c38_router.py). Output when run:

    always frontier   cost 15.00 (+0% saved)  p99 2.02s  quality 93.7%
    always small      cost  1.00 (+93% saved)  p99 0.80s  quality 83.0%
    router (thr .45)  cost  3.55 (+76% saved)  p99 1.60s  quality 87.7%
    router (thr .25)  cost  8.46 (+44% saved)  p99 1.86s  quality 91.8%
    cascade           cost  5.82 (+61% saved)  p99 2.07s  quality 96.3%

Simulated numbers, but the shape is typical. A pure router saves the most but misses the quality SLA. A cascade keeps quality and blows the p99 latency budget. The right threshold sits between them and is found by measuring, not guessing.

### ⚖️ The trade-off card

**Why this**

Measure first, then use the cheapest fix first: reusing answers and grouping requests cost nothing in accuracy; making the model smaller saves money but must be tested for quality.

**Where it breaks**

- Grouping requests can make each one slower when traffic is light.
- Shrinking a model can hurt accuracy in some areas.
- Reused answers can be out of date.
- Extra servers take time to start, so keep some ready for month-end.

**How you'd know it's getting worse**

- The slowest 1% of response times, against the agreed target.
- Running the servers above about 70% busy, where delays build up very quickly.
- How often reused answers are hit.
- The quality gap between the smaller model and the full one.
- Cost per thousand requests.

#### ⚙️ The technical version, for the interview

**Why this**

Profile, then take the cheapest lever first: caching and batching cost nothing in accuracy, compilation costs little, quantisation and distillation trade accuracy for speed, and must be measured.

**Where it breaks**

- Big batches blow the latency budget at low traffic.
- INT8 can hurt outlier-heavy layers, so calibrate per channel.
- Caches serve stale answers.
- Autoscaling lags sudden spikes: keep warm capacity.
- GPU memory fragmentation.

**How you'd know it's getting worse**

- p99 latency and error-budget burn.
- Utilisation above about 70%, because queueing delay explodes as ρ approaches 1.
- Cache hit rate.
- The accuracy gap between the quantised and full model on a fixed eval set.
- Cost per 1,000 predictions.

### 🎤 Say it in the room

> "First I define targets, like p99 under 100 ms at 2,000 requests a second, and profile end to end, because feature fetching and network hops often dominate. Then I work by layer. Model: distillation, pruning, quantisation to FP16 or INT8, which is 4× less memory than float32, with accuracy re-checked. Runtime: ONNX Runtime or TensorRT, compiled kernels. Serving: dynamic batching for throughput within a latency window, caching, and the KV cache and continuous batching for LLMs. System: stateless replicas autoscaled on queue depth, sized with Little's law, kept under about 70% utilisation because queueing delay blows up near saturation. The core trade-off is batching. Bigger batches raise throughput but add wait time, so the batch window is set by the latency SLO."

### Follow-ups they'll ask

How do you size GPU memory for an LLM?  
Weights ≈ parameters × bytes (7B at FP16 ≈ 14 GB), plus the KV cache ≈ 2 × layers × KV heads × head-dim × bytes × tokens × concurrent sequences. The KV cache often dominates at long contexts.

How do you roll out an optimised model safely?  
Shadow it against production, compare outputs and latency, then a canary at 5% with automatic rollback on SLO or metric breach.

---
[← Chapter 25](25-memory.md) · [Contents](../README.md#chapters) · [Chapter 27 →](27-deploy.md)
