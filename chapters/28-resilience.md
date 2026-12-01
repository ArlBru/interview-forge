[← Chapter 27](27-deploy.md) · [Contents](../README.md#chapters) · [Chapter 29 →](29-concurrency.md)

# Chapter 28 · When the API says 429: retries, latency and token limits

*Asked in: Accenture · Round 2 · Q14*

> How do you handle [API](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429).") failures, [retries](glossary.md#g-retry "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down."), [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") and [token](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") limits in production?

> **📁 The case file · Chapter 28** · claims stage: **Run & improve**
>
> **The business problem:** During a month-end peak the external AI provider started refusing requests, and instant automatic retries made the outage last twenty minutes.
>
> **What this chapter builds:** Standard protections: wait progressively longer between retries, stop sending requests while the provider is down, switch to a [backup model](glossary.md#g-fallback "A backup option the system switches to when the main one fails: another model, another provider or a saved answer.") or a [saved answer](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again."), and make sure a [repeated request can never](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.") pay a claim twice.
>
> **Goes in → comes out:** A dependency that sometimes fails → a service that keeps working in a reduced form
>
> **Why it matters to Bernoulli Re:** An outside provider's outage doesn't become Bernoulli Re's outage.
>
> **Next:** Chapter 29: speeding up the overnight processing.
>
> **My update for the tech lead, in plain language:** *When the outside AI provider failed at month-end, our automatic retries made it worse. I've changed it to wait longer between retries, pause completely during an outage, fall back to a backup, and never repeat an action in the claims system twice. We now degrade gracefully instead of failing outright.*

New words in this chapter, explained in the glossary:[API, service and rate limit](glossary.md#g-api)[Retry, backoff and circuit breaker](glossary.md#g-retry)[Latency](glossary.md#g-latency)[Token](glossary.md#g-token)[Fallback](glossary.md#g-fallback)[Caching](glossary.md#g-cache)[Idempotency](glossary.md#g-idempotency)[Large language model (LLM)](glossary.md#g-llm)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[Kubernetes, autoscaling and replicas](glossary.md#g-k8s)[Training, validation and test data](glossary.md#g-split)[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[Embedding](glossary.md#g-embedding)[Prefill and decode](glossary.md#g-prefill)[Model routing](glossary.md#g-routing)[Classification and regression](glossary.md#g-classreg)[Query rewriting, multi-query and HyDE](glossary.md#g-hyde)[Prompt and prompt engineering](glossary.md#g-prompt)[Chunking](glossary.md#g-chunk)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Tokenizer and BPE](glossary.md#g-bpe)[Context window](glossary.md#g-context)[p99 (the slowest 1%)](glossary.md#g-p99)[Monitoring and alerts](glossary.md#g-monitoring)[Queue](glossary.md#g-queue)[Batching](glossary.md#g-batching)

Month-end, 4:55 p.m. The [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") provider started returning [HTTP](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.") 429 (rate limited), the assistant retried instantly, every [replica](glossary.md#g-k8s "Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up.") did the same, and the retry storm kept the provider down for twenty minutes. The model was fine. The *plumbing* around it wasn't. A GenAI app is a distributed system with a slow, expensive, sometimes-unavailable dependency at its heart. Design for it.

![Robert the Bruce and the spider](../art/resilience.svg)

> **The muse: Robert the Bruce and the spider.** Legend has it that Robert the Bruce, hiding in a cave after defeat, watched a spider try again and again to swing its thread to a beam. It failed six times and succeeded on the seventh, and he rode out to win back Scotland. The story is almost certainly a later embellishment, but it has taught persistence to generations of Scottish schoolchildren.
>
> **The bridge.** Retries are the spider's lesson with one engineering amendment: don't swing again instantly. If a thousand spiders retry at the same moment, the beam breaks (the thundering herd). Back off exponentially, add jitter, give up after a few tries, and send the next spider to a different beam (fallback).

### Failures and retries

> **💡 In plain words**
>
> How to behave when an outside service fails.
>
> **Sort the errors:** retry temporary ones (overloaded, timed out, server fault); don't retry permanent ones (bad request, no permission), fix them. **Wait longer between each retry**, with some randomness, and respect the provider's "try again after" instruction. **Time limits** on every call and on the whole request. **A circuit breaker**: after repeated failures, stop calling for a while, then test with a single request. **Fallbacks**: another model or provider, then a saved answer, then an honest "please try again shortly". **An ID on every action**, so a retry never sends an order or a payment twice. **Check the output**, and retry once if it's malformed.
>
> The formulas: the wait before retry n is a random time up to a cap that doubles each time, so a thousand clients don't all retry at the same moment. The chance of success within n tries is 1 − pⁿ, but *only* if failures are independent; during a real outage they aren't, and retries just add load.

- **Classify errors.** Retry the transient ones: 429, 500–504, timeouts, dropped connections. Don't retry the permanent ones: 400 bad request, 401/403 auth, content-policy refusals. Fix those instead.
- **Exponential backoff with jitter**, honouring the provider's `Retry-After` header, with a maximum number of attempts.
- **Timeouts** on every call, plus an overall deadline for the user request.
- **Circuit breaker:** after repeated failures, stop calling for a cool-down, then send one probe (half-open).
- **Fallbacks:** a second model or provider or region, then a cached answer, then an honest "try again shortly".
- **Idempotency keys** on anything with side effects, so a retried request doesn't pay a claim twice.
- **Validate outputs:** malformed JSON gets one repair retry with the [validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") error included.

&nbsp;

    sleep_n = uniform(0, min(cap, base · 2ⁿ))

*Full jitter spreads retries out, so a thousand clients don't hit the provider again at the same instant (the "thundering herd").*

    P(success within n tries) = 1 − pⁿ   (only if failures are independent)

*With p = 0.1, three tries give 99.9%. During an outage failures are correlated, retries add load and not success, which is the breaker's job.*

### Latency

> **💡 In plain words**
>
> Four ways to make an [AI assistant](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.") feel faster. **Stream the answer** word by word, because people judge speed by how soon the first words appear. **Use small models** for the small jobs (sorting, rewriting questions) and the big model only for the final answer. **Reuse** work: saved instructions, saved answers to repeated questions, saved [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers."). **Do less**: fewer, better passages, shorter instructions, shorter answers, and run searches and tool calls at the same time rather than one after another.

- **Stream tokens.** Users judge [time-to-first-token](glossary.md#g-prefill "The two phases of a language model's work. Prefill reads the whole input at once (fast per token, done in parallel). Decode writes the answer one token at a time (slower). Time-to-first-token mostly measures prefill."), not total time.
- **Use smaller models** where they suffice ([routing](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model."), [classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many)."), [query rewriting](glossary.md#g-hyde "Techniques that improve a question before searching: rewriting a follow-up into a full question, searching with several phrasings, or (HyDE) having the AI draft a hypothetical answer and searching for passages similar to that.")), and the big model only for the final answer.
- **Cache:** provider [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") caching for long fixed prefixes, exact-match and semantic caches for repeated questions, cached embeddings.
- **Do less:** fewer, better [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") (Chapter 17), shorter prompts, capped `max_tokens`, [parallel](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") tool calls and retrieval (Chapter 29), regional endpoints.

### Token limits

> **💡 In plain words**
>
> The formula is a budget: instructions + conversation history + documents + the maximum answer length must fit within the model's limit.
>
> Count with the model's own [tokenizer](glossary.md#g-bpe "A tokenizer splits text into tokens. Byte-pair encoding (BPE) is the usual method: it starts from single characters and repeatedly merges the most frequent pairs, so common words become one token and rare words are split into pieces.") **before** sending, rather than guessing. If it's over budget: trim the history, drop the least relevant passages, summarise, or process a long document in parts and combine the results. Also check every answer: if the model reports it stopped because it ran out of space, the answer was cut off, so continue it or ask for less. Providers also limit how many tokens per minute you may send, so track that as well as the number of requests.

    T_system + T_history + T_context + T_max_output ≤ W

*Count with the model's own tokenizer before sending. When over budget: trim history (Chapter 25), drop the weakest chunks, summarise, or map-reduce over long documents.*

Also watch the response: a `finish_reason` of "length" means the answer was cut off. Continue it or ask for less. And track rate limits in tokens per minute as well as requests per minute, with a client-side limiter that keeps you under both.

### The code

```python
# Production LLM calls: retry with backoff + jitter, deadline, circuit breaker, fallback, token budget
import asyncio, random, time

class RetryableError(Exception): ...          # 429, 500-504, timeouts
class FatalError(Exception): ...              # 400 bad request, 401 auth: retrying won't help

class CircuitBreaker:
    """Stop hammering a provider that is down; probe again after a cool-down."""
    def __init__(self, threshold=3, cooldown=5.0):
        self.fails, self.threshold, self.cooldown, self.opened = 0, threshold, cooldown, None
    def allow(self):
        return self.opened is None or time.monotonic() - self.opened > self.cooldown  # half-open probe
    def record(self, ok):
        self.fails = 0 if ok else self.fails + 1
        self.opened = time.monotonic() if self.fails >= self.threshold else (None if ok else self.opened)

async def call_with_retry(fn, *, attempts=4, base=0.2, cap=4.0, timeout=2.0, breaker=None):
    for attempt in range(attempts):
        if breaker and not breaker.allow():
            raise RetryableError("circuit open")
        try:
            result = await asyncio.wait_for(fn(), timeout)               # per-call timeout
            breaker and breaker.record(True)
            return result
        except (RetryableError, asyncio.TimeoutError) as e:
            breaker and breaker.record(False)
            if attempt == attempts - 1:
                raise RetryableError(str(e) or "timeout")
            sleep = random.uniform(0, min(cap, base * 2 ** attempt))  # exponential backoff, full jitter
            print(f"  attempt {attempt + 1} failed ({e or 'timeout'}), retrying in {sleep:.2f}s")
            await asyncio.sleep(sleep)                                   # honour Retry-After if given

async def answer(prompt, providers, breakers):
    for name, fn in providers:                                           # primary, then fallback
        try:
            return name, await call_with_retry(lambda: fn(prompt), breaker=breakers[name])
        except RetryableError as e:
            print(f"  {name} gave up: {e}")
    return "cache", "Service busy. Here is the last cached answer."     # graceful degradation

def fit_budget(system, history, chunks, window=8_000, max_output=800, n=lambda t: int(len(t.split()) * 1.3)):
    """system + history + context + output must fit the window: drop oldest history, then weakest chunks."""
    history, chunks = list(history), list(chunks)                        # chunks sorted best-first
    total = lambda: n(system) + sum(map(n, history)) + sum(map(n, chunks)) + max_output
    while total() > window and len(history) > 2: history.pop(0)
    while total() > window and len(chunks) > 1: chunks.pop()
    return history, chunks, total()

random.seed(3)
calls = {"primary": 0}
async def flaky_primary(prompt):
    calls["primary"] += 1
    await asyncio.sleep(0.01)
    raise RetryableError("429 rate limited")
async def steady_fallback(prompt):
    await asyncio.sleep(0.05)
    return f"answer to: {prompt}"

breakers = {"primary": CircuitBreaker(threshold=3), "fallback": CircuitBreaker()}
print(asyncio.run(answer("Is seepage covered?", [("primary", flaky_primary), ("fallback", steady_fallback)], breakers)))
print("primary called", calls["primary"], "times; circuit open:", not breakers["primary"].allow())
h, c, t = fit_budget("You are a claims assistant.", ["turn " * 400] * 10, ["chunk " * 350] * 12)
print(f"kept {len(h)} history turns and {len(c)} chunks -> {t:,} tokens")
```

📄 [`code/28-resilience/c26_resilience.py`](../code/28-resilience/c26_resilience.py). Output when run:

      attempt 1 failed (429 rate limited), retrying in 0.05s
      attempt 2 failed (429 rate limited), retrying in 0.22s
      attempt 3 failed (429 rate limited), retrying in 0.30s
      primary gave up: circuit open
    ('fallback', 'answer to: Is seepage covered?')
    primary called 3 times; circuit open: True
    kept 3 history turns and 12 chunks -> 7,826 tokens

### ⚖️ The trade-off card

**Why this**

Waiting longer between retries recovers from short glitches without making things worse. Pausing and falling back contain longer outages. Budgeting how much text we send avoids 'too long' errors in production.

**Where it breaks**

- Retries add cost and delay, so cap them within a deadline.
- A backup model may answer differently, so test it too.
- A reused answer may be for a slightly different question.
- Silently cutting text short hides missing information.

**How you'd know it's getting worse**

- Errors by type: rate limits, provider faults, timeouts.
- Retries per request, and how long we pause during outages.
- How often the backup is used.
- Cost per answer and the share of answers cut short.

#### ⚙️ The technical version, for the interview

**Why this**

Backoff with jitter recovers from blips without causing storms. Breakers and fallbacks contain outages. Budgeting tokens before sending turns "[context length](glossary.md#g-context "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.") exceeded" from a production error into a design decision.

**Where it breaks**

- Retries multiply cost and latency, so cap them inside the request deadline.
- A fallback model may answer differently, so evaluate it too.
- Semantic caches can serve a near-match to a different question.
- Silent truncation hides missing context.

**How you'd know it's getting worse**

- Error rate by class (429 vs 5xx vs timeout).
- Retry count per request.
- Breaker open time.
- Fallback share.
- [p95](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") time-to-first-token.
- Tokens per request and share of length-truncated responses.
- Cost per answer.

### 🎤 Say it in the room

> "Failures: I classify errors and retry only transient ones, 429s, 5xx and timeouts, with exponential backoff and full jitter, honouring Retry-After, within an overall deadline. A circuit breaker stops retry storms during outages, with fallbacks to another model or region, then a cached response. Side-effecting calls carry idempotency keys. Latency: stream tokens, route simple steps to small models, use prompt and semantic caching, parallelise retrieval and tool calls, keep prompts and outputs short. Token limits: count with the real tokenizer and budget system, history, context and output against the window. Trim or summarise history, drop the weakest chunks or map-reduce long documents, and detect truncated outputs. Then [monitor](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") error classes, retries, time-to-first-token and tokens per request."

### Follow-ups they'll ask

Why jitter?  
Without it, all clients that failed together retry together at 1 s, 2 s, 4 s, re-creating the spike. Randomising the wait spreads the load.

How do you handle rate limits proactively?  
A client-side token-bucket limiter on requests and tokens per minute, [queueing](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.") with priorities (interactive before [batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.")), and spreading batch work across off-peak hours.

---
[← Chapter 27](27-deploy.md) · [Contents](../README.md#chapters) · [Chapter 29 →](29-concurrency.md)
