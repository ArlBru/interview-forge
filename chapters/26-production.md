[← Chapter 25](25-memory.md) · [Contents](../README.md#chapters) · [Chapter 27 →](27-deploy.md)

# Chapter 26 · Fast, small and ready for month-end

*Asked in: AI Eng · Round 1 · Q8 · Apple · R1 · Q1 · Apple · R2 · Q4 · Apple · R3 · Q3*

> How do you optimize an ML model for production in terms of inference [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer."), [throughput](glossary.md#g-throughput "How many requests a system can handle in a given time."), memory usage, and scalability?

> How would you reduce [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") inference costs by 70% while maintaining quality? Design a model-routing architecture (small vs frontier) with [P99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") under 2 s and quality [SLAs](glossary.md#g-observability "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it."), and validate the [routing](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.") policy.

> **📁 The case file · Chapter 26** · claims stage: **Run & improve**
>
> **The business problem:** At month-end the claims portal sends 2,000 requests a second and needs a response within a tenth of a second, while the AI bill keeps rising.
>
> **What this chapter builds:** Measures where the time goes, then speeds things up and cuts cost: [grouping requests](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently."), [reusing recent answers](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again."), using smaller and cheaper models where they're good enough, and sending only hard questions to the most expensive model.
>
> **Goes in → comes out:** A slow, expensive service → one that meets its speed target within budget
>
> **Why it matters to Bernoulli Re:** Peak periods are handled without delays, and running costs stay under control.
>
> **Next:** Chapter 27: launching and [monitoring](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") the model.
>
> **My update for the tech lead, in plain language:** *At month-end the system has to answer 2,000 requests a second, each within a tenth of a second. I measured where the time actually went before changing anything, then added caching, grouping of requests and a cheaper model for easy questions. Costs and response times are both within target now; the risk is a bigger peak than we've planned for, so I've kept spare capacity.*

New words in this chapter, explained in the glossary:[Latency](glossary.md#g-latency)[Throughput](glossary.md#g-throughput)[Large language model (LLM)](glossary.md#g-llm)[p99 (the slowest 1%)](glossary.md#g-p99)[Observability, tracing, SLO and error budget](glossary.md#g-observability)[Model routing](glossary.md#g-routing)[Batching](glossary.md#g-batching)[Caching](glossary.md#g-cache)[Monitoring and alerts](glossary.md#g-monitoring)[Feature](glossary.md#g-feature)[Attention heads, layers and parameters](glossary.md#g-multihead)[Activation function (ReLU) and residual connections](glossary.md#g-activation)[KV cache](glossary.md#g-kvcache)[Kubernetes, autoscaling and replicas](glossary.md#g-k8s)[Quantisation and distillation](glossary.md#g-quantisation)[SVM, KNN, naive Bayes and kernels](glossary.md#g-svmknn)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Embedding](glossary.md#g-embedding)[Queue](glossary.md#g-queue)[GPU and CPU](glossary.md#g-gpu)[Little's law and utilisation](glossary.md#g-littleslaw)[States, actions, value function, Bellman equation, Q-learning](glossary.md#g-mdp)[Token](glossary.md#g-token)[Prompt and prompt engineering](glossary.md#g-prompt)[Reranker and top-k](glossary.md#g-rerank)[Chunking](glossary.md#g-chunk)[ReAct, function calling and structured output](glossary.md#g-react)[API, service and rate limit](glossary.md#g-api)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Probability score and threshold (cut-off)](glossary.md#g-score)[Training, validation and test data](glossary.md#g-split)[Label (outcome)](glossary.md#g-label)[Calibration](glossary.md#g-calibration)[A/B test and shadow mode](glossary.md#g-abtest)[Guardrails](glossary.md#g-guardrails)[Drift](glossary.md#g-drift)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Deployment, container and Docker](glossary.md#g-deploy)[Rollback, blue-green and canary releases](glossary.md#g-rollback)

The claims portal calls our models on every claim submission. At month-end that's 2,000 requests a second, with a 100 ms budget at p99. First rule: *measure before you optimise*. Profile end to end, because the model is often not the slow part. [Feature](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") fetching and network hops usually are.

![The London bus and the taxi rank](../art/production.svg)

> **The muse: The London bus and the taxi rank.** Stand at a London bus stop and you're watching batching. The bus waits for passengers and then moves eighty people for the price of one driver. The taxi leaves the moment you sit down, but moves one. Neither is better: the bus is throughput, the taxi is latency, and the timetable is the batching window.
>
> **The bridge.** Little's law is the queue at the stop: people waiting = arrival rate × time spent waiting. When buses arrive almost exactly as fast as people do (utilisation near 100%), the queue explodes. That's why you run at 70% and keep a spare bus at the depot for month-end.

### Four goals that pull against each other

> **💡 In plain words**
>
> Four things you want from a live system, which trade off against each other. **Latency:** how long each request takes; report the slowest 1% as well as the typical case, because that's what frustrated users experience. **Throughput:** how many requests per second you get for the money. **Memory:** how much space the model and its working notes need, which decides what hardware it fits on. **Scalability:** keeping all three healthy as traffic grows.
>
> The table lists levers at four levels. **Model:** make it smaller or store its numbers more compactly. **Runtime:** run it with faster, specialised software. **Serving:** group requests, reuse answers, handle many requests at once. **System:** add servers automatically, choose the right hardware, prepare what you can in advance.

- **Latency** is time per request. Report p50, p95 and p99, because users feel the tail.
- **Throughput** is requests per second per pound spent.
- **Memory** is [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words."), [activations](glossary.md#g-activation "An activation function adds a bend (non-linearity) after each layer so the network can learn curved, complex patterns; ReLU is the most common. Residual connections let information skip past layers, which makes very deep networks trainable.") and caches (the [KV cache](glossary.md#g-kvcache "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation.") for LLMs). It decides what hardware fits.
- **Scalability** means keeping all three as load grows: stateless [replicas](glossary.md#g-k8s "Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up."), autoscaling, load balancing.

| Layer   | Levers                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Model   | Smaller architecture, [distillation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one."), pruning, quantisation (FP16/BF16, INT8, 4-bit for LLMs), fewer features                                                                                                                                                                                                                         |
| Runtime | ONNX Runtime, TensorRT, torch.compile, fused [kernels](glossary.md#g-svmknn "Classic classification methods. SVM (support vector machine) draws the widest possible boundary between two groups; a kernel lets it draw curved boundaries. KNN (k-nearest neighbours) labels a case by looking at the most similar past cases. Naive Bayes combines simple word or feature probabilities."), Treelite or compiled GBDTs, FlashAttention                                                                                     |
| Serving | Dynamic batching, [concurrency](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") tuning, response and [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") caches, KV cache and continuous batching for LLMs, async I/O          |
| System  | Horizontal autoscaling on QPS or [queue](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.") depth, [CPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models.") vs GPU choice, model sharding, co-locating features with the model, precomputing offline what you can |

### The maths

> **💡 In plain words**
>
> Two formulas.
>
> **Quantisation:** store each number as a small whole number (between −127 and 127) times a shared scale factor, instead of as a precise decimal. It uses a quarter of the memory and calculates faster, with a small error you must measure.
>
> **[Little's law](glossary.md#g-littleslaw "Little's law: the number of people waiting equals the arrival rate multiplied by how long each waits. Utilisation is how busy a server is. As utilisation approaches 100%, queues grow explosively."):** the number of requests in progress equals how many arrive per second times how long each takes. At 2,000 per second, each taking 25 milliseconds, you need room for 50 at once. Rosa's version: two customers a minute, each in the shop five minutes, means about ten people inside on average.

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
    batch   1:  0.014 ms/batch      70,094 items/s
    batch   8:  0.095 ms/batch      84,607 items/s
    batch  64:  0.310 ms/batch     206,247 items/s
    batch 256:  1.062 ms/batch     241,155 items/s
    concurrency needed: 50 requests in flight

### Cutting LLM cost by 70% without losing quality

> **💡 In plain words**
>
> The formula is the AI bill in one line: for each model you use, the share of requests it handles × (words in × price per word in + words out × price per word out). To cut the bill, shrink every part of it.
>
> **Fewer calls:** reuse answers to repeated questions (caching). **Cheaper models:** send easy requests to a small, cheap model and only hard ones to the expensive model (routing); usually the biggest saving. **Fewer words in:** send fewer, better document passages, condense conversation history, shorten instructions. **Fewer words out:** ask for concise answers and set a maximum length. **Bulk and own:** use [discounted](glossary.md#g-mdp "The building blocks of reinforcement learning. A state is the situation; an action is a choice; the value function estimates the total future reward from a state. The Bellman equation says a state's value is today's reward plus the (discounted) value of where you end up. Q-learning learns these values by trial and error; epsilon-greedy means usually picking the best-known action but sometimes exploring.") bulk processing for jobs that can wait overnight, and for narrow high-volume tasks, run a small model of your own.
>
> Rosa's version: don't send every customer to the head baker. The junior handles the simple orders; Rosa takes the wedding cakes.

    cost = Σ_models share_m × (tokens_in × price_in + tokens_out × price_out)

*Attack every term: fewer calls (cache), cheaper models (routing), fewer input [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") (context), fewer output tokens (limits).*

- **Route:** most requests are easy. A small model handles them and the frontier model only the hard ones. That's usually the biggest lever.
- **Cache:** provider [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") caching for long fixed system prompts, exact and semantic answer caches, embedding caches.
- **Trim input:** [rerank](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") to fewer, better [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") (Chapter 17), compress history (Chapter 25), shorter instructions.
- **Trim output:** concise answers, max_tokens, [structured outputs](glossary.md#g-react "Ways an AI uses tools. Function calling: the model outputs a precise request to run a named tool with arguments. ReAct: the model alternates reasoning ('I need the policy') and acting (calling a tool). Structured output: the answer is forced into a fixed format like a form, so code can read it.").
- **Batch and self-host:** batch [APIs](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429).") for offline jobs; a quantised open model [fine-tuned](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") or distilled for narrow, high-volume tasks.

### Designing and validating a router

> **💡 In plain words**
>
> A **router** is a small, cheap model that predicts how hard each request is, from clues like the type of task, its length and how confident the search was, and sends it to the small or the large AI model accordingly. A **cascade** is an alternative: always try the small model first, check its answer, and escalate only if it fails, at the cost of extra time on hard requests.
>
> How to prove it works: replay past requests through each routing rule, score the answers, and draw a chart of cost against quality as the [cut-off](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it.") moves. Then run it silently alongside the live system, then on a share of real traffic, while watching quality.
>
> The simulated results show the typical pattern: routing alone saves the most but drops quality too far; a cascade keeps quality but is too slow; the right setting is in between, and you find it by measuring.

- **Router:** a cheap classifier (or the small model's own confidence) predicts difficulty, using features like task type, length, retrieval scores and user tier. Optionally a *cascade*: the small model answers, a verifier checks, and failures escalate.
- **Latency SLO:** cascades add the small model's time to hard requests, so the p99 budget (here 2 s) limits how much cascading you can afford. Stream and set per-tier timeouts.
- **[Validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test)."):** replay logged traffic offline through each policy with quality [labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") (human or [calibrated](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") judge), plot cost against quality as the threshold moves, then [shadow](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers."), then A/B with quality [guardrails](glossary.md#g-guardrails "Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take."). Keep monitoring the escalation rate, quality per route and [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") in the difficulty mix.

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

Measure first, then use the cheapest fix first: reusing answers and grouping requests cost nothing in [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless."); making the model smaller saves money but must be tested for quality.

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
Shadow it against production, compare outputs and latency, then a [canary](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.") at 5% with automatic [rollback](glossary.md#g-rollback "Safe ways to release changes. A canary sends a small share of traffic to the new version first. Blue-green keeps the old version running alongside so traffic can switch back instantly. A rollback returns to the previous version.") on SLO or metric breach.

---
[← Chapter 25](25-memory.md) · [Contents](../README.md#chapters) · [Chapter 27 →](27-deploy.md)
