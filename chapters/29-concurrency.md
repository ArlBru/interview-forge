[← Chapter 28](28-resilience.md) · [Contents](../README.md#chapters) · [Chapter 30 →](30-dsa.md)

# Chapter 29 · Threads, processes or async: what are you waiting for?

*Asked in: PwC · Stage 1 · Q5*

> In Python, when would you use threading, multiprocessing, or async I/O?

> **📁 The case file · Chapter 29** · claims stage: **Run & improve**
>
> **The business problem:** The overnight job that processes 400,000 documents doesn't finish before the working day starts.
>
> **What this chapter builds:** Doing many tasks at the same time instead of one after another, within the limits the AI provider allows, and designing the work queue so each task's effect happens exactly once, even after failures and retries.
>
> **Goes in → comes out:** A slow one-at-a-time process → a fast, safe, parallel one
>
> **Why it matters to Bernoulli Re:** Information is ready when staff start work.
>
> **Next:** Chapter 30: the coding interview.
>
> **My update for the tech lead, in plain language:** *The overnight job was too slow because it handled one document at a time while waiting on the network. It now works on many at once, within the provider's limits, and finishes well before the working day. Each task records that it's done, so a retry never duplicates work.*

The nightly ingestion job embedded 400,000 chunks with one API call at a time, and took nine hours. The fix wasn't a faster computer. The job spent 98% of its time waiting on the network. The question that picks the tool is: *what is my code waiting for, the network or the CPU?*

![Escoffier's kitchen](../art/concurrency.svg)

> **The muse: Escoffier's kitchen.** Auguste Escoffier organised the professional kitchen into a brigade, and every good cook learns its lesson: work out what you're waiting for. One chef can tend ten simmering pots, because pots don't need watching while they simmer. That's **async**. Four cooks crowded around one chopping board with one knife take turns, which is **threads under the GIL**: fine for waiting on stoves, useless for chopping. Four separate kitchens chop in parallel, at the cost of four sets of equipment. That's **processes**.
>
> **The bridge.** API calls are simmering pots: await them, thousands at once. PDF parsing is chopping: give it its own kitchens. Before choosing a tool, stand in the doorway and ask whether the cooks are waiting or working.

### The rule

- **The GIL.** In standard CPython, only one thread executes Python bytecode at a time. Threads still overlap while they wait on I/O, because blocking calls release the GIL, but they don't speed up pure-Python CPU work. (Free-threaded builds from Python 3.13 are changing this, but the default build still has the GIL.)
- **asyncio:** I/O-bound work with high concurrency in one thread. Thousands of API calls, websockets, FastAPI handlers. Cheap tasks, explicit `await` points, but every library in the path must be async, and one blocking call stalls the whole event loop.
- **Threading:** I/O-bound work with blocking libraries (requests, many database drivers, boto3), or a few concurrent tasks. Also fine for NumPy, PyTorch and pdfplumber-style C extensions that release the GIL. Watch shared state: use locks or queues.
- **Multiprocessing:** CPU-bound pure-Python work: parsing, tokenising, feature engineering. True parallelism across cores, at the cost of process start-up, pickling data between processes, and memory per worker.

&nbsp;

    speed-up ≤ 1 / ((1 − p) + p / n)   (Amdahl's law)

*Even with n workers, the serial fraction (1 − p) caps the gain, so measure what's actually parallelisable.*

### The code

```python
# Threading vs multiprocessing vs asyncio: match the tool to what you are waiting on
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

def fetch_blocking(i):            # I/O-bound: e.g. requests.get to an embedding API
    time.sleep(0.2); return i

async def fetch_async(i, limit):  # I/O-bound, async client (httpx.AsyncClient, aiohttp)
    async with limit:             # cap concurrency: APIs have rate limits
        await asyncio.sleep(0.2); return i

def parse_pdf(n):                 # CPU-bound: parsing, tokenising, feature maths
    return sum(i * i for i in range(n))

def timed(label, fn):
    t = time.perf_counter(); fn(); print(f"{label:<34}{time.perf_counter() - t:6.2f}s")

async def run_async():
    limit = asyncio.Semaphore(50)
    return await asyncio.gather(*(fetch_async(i, limit) for i in range(40)))

if __name__ == "__main__":        # required for multiprocessing on macOS/Windows
    timed("I/O  sequential (40 calls)", lambda: [fetch_blocking(i) for i in range(40)])
    with ThreadPoolExecutor(max_workers=20) as ex:
        timed("I/O  threads (20 workers)", lambda: list(ex.map(fetch_blocking, range(40))))
    timed("I/O  asyncio (one thread)", lambda: asyncio.run(run_async()))
    jobs = [3_000_000] * 8
    timed("CPU  sequential (8 parses)", lambda: [parse_pdf(n) for n in jobs])
    with ThreadPoolExecutor(8) as ex:
        timed("CPU  threads (GIL serialises)", lambda: list(ex.map(parse_pdf, jobs)))
    with ProcessPoolExecutor(4) as ex:
        timed("CPU  processes (process pool)", lambda: list(ex.map(parse_pdf, jobs)))
```

📄 [`code/29-concurrency/c20_concurrency.py`](../code/29-concurrency/c20_concurrency.py). Output when run:

    I/O  sequential (40 calls)          8.01s
    I/O  threads (20 workers)           0.40s
    I/O  asyncio (one thread)           0.20s
    CPU  sequential (8 parses)          1.30s
    CPU  threads (GIL serialises)       1.80s
    CPU  processes (process pool)       0.75s

Run on a two-core machine, so the process pool's gain is capped near 2×. Threads give nothing on CPU work, exactly as the GIL predicts.

### ⚖️ The trade-off card

**Why this**

Match the approach to what's slowing us down: waiting on the network, waiting on older tools, or genuinely heavy computing. The overnight job now runs many requests at once within the provider's limits.

**Where it breaks**

- One slow step can freeze everything if it isn't handled properly.
- Sending too many requests at once gets us throttled by the provider.
- Running separate processes uses a lot more memory.
- Tasks sharing data at the same time can corrupt it.

**How you'd know it's getting worse**

- Signs the system is stalling while it waits.
- How often the provider refuses or times out requests.
- Whether the computer is busy or idle while the job runs.
- Memory use growing over time.

#### ⚙️ The technical version, for the interview

**Why this**

Match the tool to the bottleneck: async for many network waits, threads for blocking I/O libraries, processes for Python CPU work. Embedding calls became async with a semaphore at the provider's rate limit, and the job went from nine hours to minutes.

**Where it breaks**

- A blocking call inside async code freezes everything.
- Unbounded concurrency hits rate limits and gets throttled (HTTP 429).
- Processes duplicate memory, and large arguments are slow to pickle.
- Race conditions with shared mutable state in threads.

**How you'd know it's getting worse**

- Event-loop lag metrics.
- 429 and timeout rates.
- CPU utilisation: one core pinned means you need processes; idle CPU while waiting means you need async or threads.
- Worker memory growth.

### 🎤 Say it in the room

> "I start from what the code waits on. Because of CPython's GIL, threads don't parallelise pure-Python CPU work, but they do overlap I/O, since blocking calls release the GIL. So: asyncio for high-concurrency I/O like thousands of LLM or embedding API calls, with a semaphore for rate limits, as long as the whole stack is async. Threads for I/O with blocking libraries, or C extensions that release the GIL. Multiprocessing for CPU-bound Python like parsing PDFs or feature engineering, accepting the pickling and memory cost. In a FastAPI service: async endpoints for I/O, sync endpoints for model calls (FastAPI puts them in a thread pool), and a process pool or separate workers for heavy CPU jobs."

### Follow-ups they'll ask

Can you mix them?  
Yes. `loop.run_in_executor` or `asyncio.to_thread` pushes blocking or CPU work out of the event loop into a thread or process pool.

Why `if __name__ == "__main__"`?  
On platforms that "spawn" new processes (Windows, macOS by default), each child re-imports the main module. Without the guard, it would recursively start more workers.

---
[← Chapter 28](28-resilience.md) · [Contents](../README.md#chapters) · [Chapter 30 →](30-dsa.md)
