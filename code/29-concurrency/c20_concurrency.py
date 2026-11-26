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
