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
