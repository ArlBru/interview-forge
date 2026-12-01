[← Chapter 29](29-concurrency.md) · [Contents](../README.md#chapters) · [Chapter 31 →](31-gym.md)

# Chapter 30 · The whiteboard round: think out loud, then code

*Asked in: AI Eng · Round 2 · Q4 · Wipro · Round 2 · Q3 · Bain · R2 · Q2, Q4 · AIMLInterviews · ML coding · Core-18 · Q1 · Core-18 · Q2 · Core-18 · Q3*

> Write Python code to solve a medium-level data structures and algorithms problem. Explain your approach, time complexity, and space complexity.

> Python: find the second-largest element in a list, with time and space complexity.

> Bain: walk through the architecture of your [Order Book](glossary.md#g-dsa "Standard data structures. A hash map finds an item by key instantly. A heap keeps the largest (or smallest) item on top. An LRU cache keeps recently used items and drops the oldest. Union-find groups connected items. Big-O describes how running time grows with the size of the input.") project; its use cases in high-frequency trading. Plus the classic ML-coding round: implement it from scratch.

> How do lists, tuples, sets and dictionaries differ? How would you handle missing values, duplicates and [outliers](glossary.md#g-outliers "Outliers are values far from the rest. A z-score measures how many standard deviations from average a value is; the IQR rule flags values well outside the middle half of the data.")? What is the difference between NumPy arrays and pandas DataFrames?

> **📁 The case file · Chapter 30** · claims stage: **Run & improve**
>
> **The business problem:** Interviewers want to see you write correct, efficient code under time pressure.
>
> **What this chapter builds:** Practice with the standard coding techniques interviewers expect, each tied to a real task in the claims system.
>
> **Goes in → comes out:** A coding question → working code you can explain
>
> **Why it matters to Bernoulli Re:** This is how technical interviews test basic engineering skill.
>
> **Next:** Chapter 31: writing the core methods from scratch.
>
> **My update for the tech lead, in plain language:** *Interview practice only: standard coding techniques, each tied to a real task in our system.*

New words in this chapter, explained in the glossary:[Heap, hash map, LRU cache, union-find and Big-O](glossary.md#g-dsa)[Outliers, z-score and IQR](glossary.md#g-outliers)[Hashing](glossary.md#g-hashing)[Caching](glossary.md#g-cache)[Reranker and top-k](glossary.md#g-rerank)[Softmax, sigmoid and logits](glossary.md#g-softmax)[KV cache](glossary.md#g-kvcache)[RLHF, reward model, PPO, DPO and GRPO](glossary.md#g-rlhf)[Transformer and attention](glossary.md#g-transformer)[Sampling, top-k, top-p and beam search](glossary.md#g-sampling)[CLIP and contrastive learning](glossary.md#g-clip)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Retry, backoff and circuit breaker](glossary.md#g-retry)[Idempotency](glossary.md#g-idempotency)[Vanishing and exploding gradients, numerical stability](glossary.md#g-vanishing)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Queue](glossary.md#g-queue)[Class imbalance (rare events)](glossary.md#g-imbalance)[Feature](glossary.md#g-feature)[Latency](glossary.md#g-latency)[Deployment, container and Docker](glossary.md#g-deploy)[Label (outcome)](glossary.md#g-label)[Training, validation and test data](glossary.md#g-split)[Embedding](glossary.md#g-embedding)[Vector database and index](glossary.md#g-vectordb)[Scaling, normalising, encoding and imputation](glossary.md#g-preprocessing)[Machine learning, AI and deep learning](glossary.md#g-ml)[Chunking](glossary.md#g-chunk)[Dataset and snapshot](glossary.md#g-dataset)[Reservoir sampling, Count-Min and Misra–Gries](glossary.md#g-sketch)[Threads, processes and the GIL](glossary.md#g-threads)

The interviewer cares less about the answer than about how you get there. Use the same six steps every time: **clarify** (inputs, duplicates, empty cases), **examples** (including edge cases), **brute force** stated out loud with its complexity, **optimise** (what's repeated? what can a [hash](glossary.md#g-hashing "A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets.") map, heap or two pointers remove?), **code** cleanly, and **test** by walking an example through and stating time and space.

![Young Gauss and the sum of 1 to 100](../art/dsa.svg)

> **The muse: Young Gauss and the sum of 1 to 100.** The story goes that a schoolteacher, wanting a quiet hour, told his class to add up the numbers from 1 to 100. Young Carl Friedrich Gauss handed in the answer almost at once: 5,050. He'd noticed that 1 + 100, 2 + 99, 3 + 98… always make 101, and that there are 50 such pairs. The tale may be embellished. Its lesson isn't.
>
> **The bridge.** Every whiteboard problem is a sum from 1 to 100. Say the brute force out loud, then look for the structure that removes repeated work: two running variables instead of a sort for the silver medal (second largest), buckets bounded by n for top-k, a map plus a linked list for the LRU. Interviewers aren't hiring the adder. They're hiring the noticer.

### Problem 1: second-largest element

> **💡 In plain words**
>
> A warm-up that tests habits more than cleverness. **First ask what's meant:** in \[4, 9, 9\], is the second largest 9 or 4? What about an empty list? **Then give the simple answer**: sort and take the second from the end, which works but takes longer than necessary (O(n log n)). **Then the efficient one:** walk through the list once, keeping track of the top two values (O(n), no extra memory). And say why the tempting shortcut (remove the maximum, then take the maximum again) is wrong: it changes the input and gets duplicates wrong.

Clarify first: with \[4, 9, 9\], is the answer 9 or 4? Usually "second largest *distinct*" is meant, so 4. What should an empty list or \[5, 5\] return? Brute force: `sorted(set(nums))[-2]` is O(n log n) time and O(n) space. Optimal: one pass tracking the top two, O(n) time and O(1) space. Avoid `nums.remove(max(nums))`: it's two passes, it mutates the input, and it gets duplicates wrong.

### Problem 2: top-k most frequent loss causes

> **💡 In plain words**
>
> Find the k most common items. Three approaches, each faster than the last: sort everything by count; keep a small "heap" of the best k seen so far, so you never sort everything; or group items into buckets by their count (a count can't exceed the number of items) and read the buckets from the top. Big-O notation (n log n, n log k, n) describes how the time grows as the list gets longer.

Sorting all counts is O(n log n). A min-heap of size k gives O(n log k). Bucket sort by frequency gives O(n), because a frequency can't exceed n.

### Problem 3: LRU cache, as used for query embeddings

> **💡 In plain words**
>
> An **LRU [cache](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.")** keeps recently used items and throws out the one used longest ago when it's full. The goal is that both looking something up and adding something take constant time, however big the cache. The trick is to combine two structures: a **dictionary** to find any item instantly, and a **doubly linked list** to keep items in order of use, so moving one to the front or dropping the oldest is instant too. Python's OrderedDict already does both.

We want get and put in O(1). A hash map gives O(1) lookup, and a doubly linked list gives O(1) move-to-front and eviction. Python's `OrderedDict` is both.

### The code

```python
# Chapter 11: two medium problems you can solve on a whiteboard
from collections import Counter, OrderedDict
import heapq

def top_k_frequent(items, k):
    """Bucket sort by frequency. Time O(n), space O(n)."""
    counts = Counter(items)                       # O(n)
    buckets = [[] for _ in range(len(items) + 1)]
    for item, c in counts.items():
        buckets[c].append(item)
    out = []
    for c in range(len(buckets) - 1, 0, -1):      # highest frequency first
        for item in buckets[c]:
            out.append(item)
            if len(out) == k:
                return out
    return out

def top_k_heap(items, k):
    """Heap version. Time O(n log k), space O(n). Better when k is tiny."""
    return [x for x, _ in heapq.nlargest(k, Counter(items).items(), key=lambda kv: kv[1])]

class LRUCache:
    """get and put in O(1): a hash map + a doubly linked list (OrderedDict is both)."""
    def __init__(self, capacity):
        self.cap, self.data = capacity, OrderedDict()
    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)                # mark as most recently used
        return self.data[key]
    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.cap:
            self.data.popitem(last=False)         # evict least recently used

def second_largest(nums):
    """Largest value strictly below the max. One pass: time O(n), space O(1)."""
    first = second = None
    for x in nums:
        if first is None or x > first:
            first, second = x, first            # old max becomes runner-up
        elif x != first and (second is None or x > second):
            second = x
    return second                               # None if fewer than 2 distinct values

causes = ["flood", "fire", "flood", "theft", "flood", "fire", "hail"]
assert top_k_frequent(causes, 2) == ["flood", "fire"]
assert top_k_heap(causes, 2) == ["flood", "fire"]
assert top_k_frequent([], 3) == []
cache = LRUCache(2)
cache.put("a", 1); cache.put("b", 2); cache.get("a"); cache.put("c", 3)
assert cache.get("b") == -1 and cache.get("a") == 1 and cache.get("c") == 3
assert second_largest([4, 9, 2, 9, 7]) == 7          # duplicates of the max
assert second_largest([-3, -1, -2]) == -2 and second_largest([5, 5]) is None
assert second_largest([]) is None
print("all tests pass")
```

📄 [`code/30-dsa/c11_dsa.py`](../code/30-dsa/c11_dsa.py). Output when run:

    all tests pass

| Solution                                                                                                                                                                                                         | Time       | Space       | Note                                                                 |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------|-------------|----------------------------------------------------------------------|
| Second largest, one pass                                                                                                                                                                                         | O(n)       | O(1)        | Handles duplicates and returns None for fewer than 2 distinct values |
| Second largest, sort a set                                                                                                                                                                                       | O(n log n) | O(n)        | Fine as a first answer; say why you'd improve it                     |
| [Top-k](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top."), bucket sort | O(n)       | O(n)        | Best for exact counts in memory                                      |
| Top-k, heap                                                                                                                                                                                                      | O(n log k) | O(n + k)    | Best when k is tiny; nlargest uses a heap                            |
| LRU get and put                                                                                                                                                                                                  | O(1)       | O(capacity) | Hash map + doubly linked list                                        |

### The ML coding round: write the classics from scratch

> **💡 In plain words**
>
> Many interviews include a round where you write basic machine-learning code by hand, without libraries. The four most common are shown in the code below. Others already appear earlier in the course. Practise until you can write them from memory and explain each line.

Many AI and ML loops add an ML-coding round. The AIMLInterviews guide lists 41 such problems, from [softmax](glossary.md#g-softmax "A model's raw output scores are called logits. A sigmoid squashes a single score into a probability between 0 and 1. Softmax turns a list of scores into probabilities that add up to 1.") and k-means to [KV](glossary.md#g-kvcache "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation.") caches and [DPO](glossary.md#g-rlhf "Ways of teaching a language model preferred behaviour after its first training. RLHF: people compare pairs of answers, a reward model learns their preferences, and the language model is trained (often with PPO) to score well. DPO learns directly from the comparisons, more cheaply. GRPO and verifiable rewards train on tasks where answers can be automatically checked, like maths.") losses. The four below are the ones most often expected from memory. Others are already in this course: [attention](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") (Chapter 9), [sampling](glossary.md#g-sampling "Ways a model chooses each next token from its list of probabilities. Greedy: always the most likely. Top-k / top-p: pick randomly among only the most likely few. Beam search: keep several candidate sentences going and pick the best at the end.") and KV cache (Chapter 11), [contrastive](glossary.md#g-clip "Contrastive learning teaches a model by showing it pairs that match and pairs that don't, and pushing matches together and mismatches apart. CLIP (OpenAI, 2021) used it on hundreds of millions of image–caption pairs, so pictures and their descriptions end up with similar numbers.") loss (Chapter 14), [LoRA](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") (Chapter 10), DPO (Chapter 23), sliding-window memory (Chapter 25), [retries](glossary.md#g-retry "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down.") with [idempotency](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.") (Chapters 24 and 28).

```python
# The ML coding round: classics you may be asked to write from scratch
import numpy as np
rng = np.random.default_rng(35)

def softmax_cross_entropy(logits, y):
    """Numerically stable: subtract the row max, use log-sum-exp."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(y)), y].mean()

def kmeans(X, k, iters=50, seed=0):
    r = np.random.default_rng(seed)
    C = [X[r.integers(len(X))]]                                                 # k-means++ init:
    for _ in range(k - 1):                                                     # far points are likelier
        d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[r.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        labels = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)       # assign
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
        if np.allclose(new, C): break                                          # converged
        C = new                                                                # update
    return C, labels

def reservoir_sample(stream, k, seed=0):
    """Uniform sample of k items from a stream of unknown length, O(k) memory."""
    r = np.random.default_rng(seed); out = []
    for i, x in enumerate(stream):
        if i < k: out.append(x)
        elif (j := r.integers(0, i + 1)) < k: out[j] = x
    return out

def roc_auc(y, s):
    """P(score of a random positive > random negative), ties count half. O(n log n) via ranks."""
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                                     # average tied ranks
        m = s == v; ranks[m] = ranks[m].mean()
    pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

print("CE with logits of 1000, no overflow:", abs(round(softmax_cross_entropy(np.array([[1000., 0.], [0., 1000.]]), np.array([0, 1])), 6)))
X = np.vstack([rng.normal(c, 0.3, (50, 2)) for c in [(0, 0), (3, 3), (0, 3)]])
C, _ = kmeans(X, 3); print("k-means centres:", np.round(C[np.argsort(C[:, 0] + C[:, 1])], 1).tolist())
print("reservoir of 5 from 1..1,000,000:", reservoir_sample(range(1, 1_000_001), 5))
y = rng.integers(0, 2, 2000); s = y + rng.normal(0, 1, 2000)
from sklearn.metrics import roc_auc_score
print(f"ROC-AUC mine {roc_auc(y, s):.4f}  sklearn {roc_auc_score(y, s):.4f}")
```

📄 [`code/30-dsa/c35_ml_coding.py`](../code/30-dsa/c35_ml_coding.py). Output when run:

    CE with logits of 1000, no overflow: 0.0
    k-means centres: [[-0.0, -0.0], [0.0, 3.0], [3.1, 3.1]]
    reservoir of 5 from 1..1,000,000: [300103, 909048, 600035, 355475, 467323]
    ROC-AUC mine 0.7649  sklearn 0.7649

### Problem 4: a limit order book

> **💡 In plain words**
>
> An **order book** is the list of everyone currently willing to buy (bids) and sell (asks) a stock, at each price. A new order is matched against the best price on the other side, and among equal prices, the earliest order goes first. Anything unmatched waits on the book.
>
> In code: two heaps (one for bids, one for asks) keep the best price instantly available; cancelled orders are marked and cleaned up when they reach the top. Real exchanges keep a [queue](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.") at each price level and run one matching engine per stock, for predictability.
>
> Why it matters: the book is a live picture of supply and demand. The gap between best buy and best sell (the spread), and whether there's more buying or selling interest ([imbalance](glossary.md#g-imbalance "When one outcome is far rarer than the other, which is true of fraud, failures and market shocks.")), help predict very short-term moves. At high-frequency speeds, microseconds and predictability matter more than clever models.

An order book holds resting buy orders (bids) and sell orders (asks). An incoming order matches against the best opposite price, earliest order first (price-time priority), and any remainder rests on the book. Two heaps give O(log n) inserts and O(1) best-price lookups. Cancellations are marked and lazily removed when they reach the top. In real exchanges, each price level is a FIFO queue in a sorted map, and the matching engine is single-threaded per instrument for determinism.

**Why it matters in high-frequency trading:** the book *is* the market's state. [Features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") like the bid–ask spread, mid-price, order-book imbalance (bid volume minus ask volume, divided by their sum) and queue position are short-horizon predictors of price moves. And at HFT speeds, [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") (microseconds), memory layout and determinism matter more than model complexity, which is why such systems are written in C++ or Rust, with Python for research.

```python
# A limit order book: price-time priority with two heaps and lazy cancellation
import heapq, itertools
from dataclasses import dataclass

@dataclass
class Order:
    id: int; side: str; price: float; qty: int; live: bool = True

class OrderBook:
    """Best bid = highest buy, best ask = lowest sell. Ties go to the earliest order (FIFO)."""
    def __init__(self):
        self.bids, self.asks, self.orders, self.seq = [], [], {}, itertools.count()

    def add(self, oid, side, price, qty):                       # O(log n) per insert + matches
        o, trades = Order(oid, side, price, qty), []
        book, cross = (self.asks, lambda p: p <= price) if side == "buy" else (self.bids, lambda p: p >= price)
        while o.qty and book:
            key, _, top = book[0]
            if not top.live: heapq.heappop(book); continue      # lazy delete of cancelled orders
            best = key if side == "buy" else -key
            if not cross(best): break
            fill = min(o.qty, top.qty); o.qty -= fill; top.qty -= fill
            trades.append((top.id, oid, best, fill))            # trade at the resting order's price
            if top.qty == 0: top.live = False; heapq.heappop(book)
        if o.qty:                                               # rest the remainder on the book
            heapq.heappush(self.bids if side == "buy" else self.asks,
                           (-price if side == "buy" else price, next(self.seq), o))
            self.orders[oid] = o
        return trades

    def cancel(self, oid):                                      # O(1): mark, clean up later
        if oid in self.orders: self.orders[oid].live = False

    def top(self):
        for book in (self.bids, self.asks):
            while book and not book[0][2].live: heapq.heappop(book)
        bid = -self.bids[0][0] if self.bids else None
        ask = self.asks[0][0] if self.asks else None
        return bid, ask

ob = OrderBook()
ob.add(1, "sell", 101.0, 5); ob.add(2, "sell", 101.0, 5); ob.add(3, "sell", 102.0, 10)
ob.add(4, "buy", 99.0, 7); ob.cancel(4); ob.add(5, "buy", 98.5, 3)
print("trades:", ob.add(6, "buy", 101.5, 8))                   # fills order 1 fully, then 2 partly
bid, ask = ob.top()
print(f"best bid {bid}, best ask {ask}, spread {ask - bid:.2f}, mid {(ask + bid) / 2:.2f}")
assert ob.top() == (98.5, 101.0)
```

📄 [`code/30-dsa/c36_orderbook.py`](../code/30-dsa/c36_orderbook.py). Output when run:

    trades: [(1, 6, 101.0, 5), (2, 6, 101.0, 3)]
    best bid 98.5, best ask 101.0, spread 2.50, mid 99.75

### Python and data essentials: containers, NumPy vs pandas, cleaning

> **💡 In plain words**
>
> **The four basic [containers](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first."):** a list (an ordered sequence you can change), a tuple (an ordered record you can't change, so it can be used as a lookup key), a set (unique items, with instant "is this in it?" checks) and a dict (key → value lookups).
>
> **NumPy versus pandas:** NumPy holds a block of numbers of one type, ideal for fast maths and model inputs. pandas holds a [labelled](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") table whose columns can be different types, ideal for joining, grouping, handling missing values and dates. pandas is built on NumPy.
>
> **Cleaning data:** for duplicates, decide which version wins; for missing values, ask whether the gap itself means something, mark it, and fill it using [training data](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") only; for extreme values, flag and investigate rather than delete, because they may be the most important records.

| Type  | Ordered         | Mutable | Duplicates  | Lookup       | Use for                                                          |
|-------|-----------------|---------|-------------|--------------|------------------------------------------------------------------|
| list  | Yes             | Yes     | Yes         | O(n) search  | Sequences you append to and iterate                              |
| tuple | Yes             | No      | Yes         | O(n) search  | Fixed records; hashable, so usable as dict keys (claim_id, year) |
| set   | No              | Yes     | No          | O(1) average | Membership tests, de-duplication, set algebra                    |
| dict  | Insertion order | Yes     | Unique keys | O(1) average | Key → value mappings, counting, caches                           |

**NumPy versus pandas:** a NumPy array is one block of a single dtype with positional indexing and fast vectorised maths: model inputs, matrices, [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers."). A pandas DataFrame is a labelled table of columns that can each have a different type, with [indexes](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast."), joins, group-bys, missing-value handling and time series: claims extracts, feature engineering. pandas is built on NumPy, and `.to_numpy()` hands the numbers to a model.

**Cleaning a claims extract:** *duplicates*: decide the business key and which version wins (here, the latest update per claim). *Missing values*: ask whether missingness is informative, add an indicator, [impute](glossary.md#g-preprocessing "Preparing data before modelling. Scaling or standardising puts numbers on comparable scales; encoding turns categories (like 'sector') into numbers; imputation fills in missing values sensibly.") with training-set statistics or use a model that handles NaNs. *Outliers*: flag with IQR or z-scores, then investigate. A £250,000 claim may be a genuine large loss to keep, cap or model separately, not an error to delete.

```python
# Python & data essentials: containers, NumPy vs pandas, and cleaning a claims extract
import time
import numpy as np
import pandas as pd

# 1. Containers: pick by mutability, ordering, uniqueness and lookup cost
perils_list = ["flood", "fire", "flood"]          # ordered, mutable, duplicates allowed, O(n) membership
claim_key = ("CLM-00042", 2026)                   # ordered, IMMUTABLE -> hashable, can be a dict key or set member
perils_set = set(perils_list)                     # unordered, unique, O(1) average membership
paid_by_claim = {claim_key: 1200.0}               # key -> value, O(1) average lookup, insertion-ordered (3.7+)
big = list(range(1_000_000)); big_set = set(big)
t = time.perf_counter(); 999_999 in big; t_list = time.perf_counter() - t
t = time.perf_counter(); 999_999 in big_set; t_set = time.perf_counter() - t
print(f"membership: list {t_list * 1e3:.2f} ms vs set {t_set * 1e6:.1f} µs | unique perils {sorted(perils_set)}")
try:
    {["mutable", "list"]: 1}
except TypeError as e:
    print("lists can't be dict keys:", e)

# 2. NumPy vs pandas: one typed block of numbers vs a labelled table of mixed columns
arr = np.array([[1200.0, 3], [560.0, 1]])         # homogeneous dtype, positional, fast vectorised maths
df = pd.DataFrame({"claim_id": ["CLM-1", "CLM-2"], "paid": [1200.0, 560.0], "peril": ["flood", "fire"]})
print("numpy dtype:", arr.dtype, "| pandas dtypes:", dict(df.dtypes.astype(str)))
print("pandas sits on numpy:", type(df["paid"].to_numpy()).__name__)

# 3. Cleaning: missing values, duplicates, outliers
raw = pd.DataFrame({
    "claim_id": ["CLM-1", "CLM-2", "CLM-2", "CLM-3", "CLM-4", "CLM-5", "CLM-6"],
    "updated": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-09", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"]),
    "paid": [1200.0, 560.0, 640.0, np.nan, 900.0, 250_000.0, 700.0],
    "days_to_report": [3, 10, 10, 7, np.nan, 2, 5]})
# duplicates: same claim re-sent by a later extract -> keep the latest version per business key
clean = raw.sort_values("updated").drop_duplicates("claim_id", keep="last")
# missing: record that it was missing (often informative), then impute with TRAINING statistics
for col in ["paid", "days_to_report"]:
    clean[col + "_missing"] = clean[col].isna()
    clean[col] = clean[col].fillna(clean[col].median())
# outliers: flag with the IQR rule. A £250k claim may be real (a large loss), so flag, don't delete
q1, q3 = clean["paid"].quantile([0.25, 0.75]); fence = q3 + 1.5 * (q3 - q1)
clean["paid_outlier"] = clean["paid"] > fence
print(clean[["claim_id", "paid", "paid_missing", "paid_outlier"]].to_string(index=False))
```

📄 [`code/30-dsa/c48_python_basics.py`](../code/30-dsa/c48_python_basics.py). Output when run:

    membership: list 7.15 ms vs set 1.7 µs | unique perils ['fire', 'flood']
    lists can't be dict keys: unhashable type: 'list'
    numpy dtype: float64 | pandas dtypes: {'claim_id': 'str', 'paid': 'float64', 'peril': 'str'}
    pandas sits on numpy: ndarray
    claim_id     paid  paid_missing  paid_outlier
       CLM-1   1200.0         False         False
       CLM-3    900.0          True         False
       CLM-4    900.0         False         False
       CLM-5 250000.0         False          True
       CLM-6    700.0         False         False
       CLM-2    640.0         False         False

### Python and data fluency

> **💡 In plain words**
>
> Many interviews start with plain Python before any [machine learning](glossary.md#g-ml "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound."). They check a few habits: process whole columns at once instead of looping row by row; when joining tables, state how many matches you expect, so duplicates can't silently multiply rows; group and summarise; read large files in [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") rather than all at once; label types; and write small tests.

Many screens open with "write some Python" before any ML. What they check: vectorising instead of looping, merging safely (declaring the cardinality you expect), groupby and aggregation, generators for streaming large files, type hints, and small tests. These habits show up in every other chapter's code.

```python
# Python and data fluency interviewers probe: vectorise, merge safely, stream, type, test
import time
from typing import Iterator
import numpy as np
import pandas as pd

rng = np.random.default_rng(43)
claims = pd.DataFrame({"claim_id": range(200_000), "policy_id": rng.integers(0, 50_000, 200_000),
                       "paid": rng.lognormal(7, 1, 200_000)})
policies = pd.DataFrame({"policy_id": range(50_000), "region": rng.choice(["N", "S", "E", "W"], 50_000)})

t = time.perf_counter(); slow = [p * 1.2 if p > 1000 else p for p in claims.paid]; t_loop = time.perf_counter() - t
t = time.perf_counter(); fast = np.where(claims.paid > 1000, claims.paid * 1.2, claims.paid); t_vec = time.perf_counter() - t
print(f"loop {t_loop * 1e3:.0f} ms vs vectorised {t_vec * 1e3:.1f} ms  (same result: {np.allclose(slow, fast)})")

# Merges: declare the expected cardinality, or a duplicated key silently multiplies rows
merged = claims.merge(policies, on="policy_id", how="left", validate="many_to_one")
summary = merged.groupby("region", as_index=False).agg(claims=("claim_id", "size"), paid=("paid", "sum"))
print(summary.round(0).to_string(index=False))
try:
    claims.merge(pd.concat([policies, policies.head(1)]), on="policy_id", validate="many_to_one")
except pd.errors.MergeError as e:
    print("caught duplicate key:", str(e)[:48], "...")

def read_in_batches(n_rows: int, batch: int = 50_000) -> Iterator[pd.DataFrame]:
    """Generators keep memory flat: process a stream without loading it all."""
    for start in range(0, n_rows, batch):
        yield claims.iloc[start:start + batch]
print("streamed total paid matches:", np.isclose(sum(b.paid.sum() for b in read_in_batches(len(claims))), claims.paid.sum()))
```

📄 [`code/30-dsa/c43_python.py`](../code/30-dsa/c43_python.py). Output when run:

    loop 22 ms vs vectorised 3.0 ms  (same result: True)
    region  claims       paid
         E   50323 91569357.0
         N   49621 89074597.0
         S   49330 88823629.0
         W   50726 91403244.0
    caught duplicate key: Merge keys are not unique in right dataset; not  ...
    streamed total paid matches: True

### ⚖️ The trade-off card

**Why this**

Start with the simple, slow solution, then remove the repeated work with the right data structure.

**Where it breaks**

- Not clarifying edge cases, such as duplicate values, gives 'wrong' answers.
- Data too big to fit in memory needs approximate methods.
- Shared structures used by several tasks at once need protecting.
- For small inputs, the simple approach is fine.

**How you'd know it's getting worse**

- Tests for edge cases written before saying 'done'.
- In live systems, how often the cache helps and how much memory it uses.

#### ⚙️ The technical version, for the interview

**Why this**

Name the brute force, then remove the repeated work with the right structure. For second-largest, two variables replace a sort. Bucket sort exploits the fact that frequencies are bounded by n. The LRU pairs a map with a list.

**Where it breaks**

- Unclarified duplicates give a "wrong" second-largest.
- Streams too big for memory: approximate top-k with [Misra–Gries](glossary.md#g-sketch "Techniques for data too large to keep. Reservoir sampling keeps a fair random sample from an endless stream. Count-Min and Misra–Gries estimate counts and most frequent items using little memory.") or Count-Min sketch.
- A shared LRU across [threads](glossary.md#g-threads "Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async.") needs a lock.
- Big-O hides constants: for n = 50, sorting is fine.

**How you'd know it's getting worse**

- Tests for edge cases (empty, all equal, negatives, ties) written before you say "done".
- In production: cache hit rate and memory, and the error of sketch-based counts.

### 🎤 Say it in the room

> "For second-largest, I'd confirm we mean the largest distinct value below the maximum, and what to return for fewer than two distinct values. The brute force is sorting the unique values: n log n time and linear space. Better is one pass with two variables. If x beats first, second takes first's old value and first becomes x. Else if x differs from first and beats second, it becomes second. That's O(n) time, O(1) space, and it handles duplicates and negatives. I'd test it on \[4, 9, 2, 9, 7\], \[5, 5\], negatives and the empty list."

### Follow-ups they'll ask

k-th largest in general?  
A min-heap of size k, O(n log k), or quickselect, O(n) on average and O(n²) in the worst case.

Thread-safe LRU?  
Wrap get and put in a lock, or use `functools.lru_cache` for pure functions. Distributed caching goes to Redis with TTLs.

---
[← Chapter 29](29-concurrency.md) · [Contents](../README.md#chapters) · [Chapter 31 →](31-gym.md)
