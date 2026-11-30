[← Chapter 17](17-topk.md) · [Contents](../README.md#chapters) · [Chapter 19 →](19-docintel.md)

# Chapter 18 · "Show me claims like this one": search and recommendation at scale

*Asked in: AI Eng · Round 2 · Q2*

> Design a scalable recommendation or search system. Explain data ingestion, feature engineering, model selection, online inference, and monitoring.

> **📁 The case file · Chapter 18** · claims stage: **Investigate**
>
> **The business problem:** Adjusters want one button that shows the ten most similar past claims and how they ended.
>
> **What this chapter builds:** A similar-claims search: a fast first pass narrows millions of claims to a shortlist, a more careful step ranks it, and the system learns from which results adjusters actually find useful.
>
> **Goes in → comes out:** A new claim → similar past claims and their outcomes
>
> **Why it matters to Bernoulli Re:** Decisions are informed by how comparable cases were settled, making them faster and more consistent.
>
> **Next:** Chapter 19: the document platform.
>
> **My update for the tech lead, in plain language:** *I've built the 'show me similar past claims' search: a quick first pass to shortlist, then a careful ranking, and it learns from what users actually open. The risk is that it only ever shows what it already shows, so a small share of results is deliberately varied so it keeps learning.*

Adjusters asked for one button: open a claim, see the ten most similar past claims and how they ended. It's a search system and a recommender at the same time, and the design is the industry-standard funnel: cheap and wide first, expensive and precise last.

![Emma, the overconfident matchmaker](../art/search.svg)

> **The muse: Emma, the overconfident matchmaker.** Jane Austen's Emma Woodhouse is sure she knows who suits whom. She steers Harriet away from a farmer who loves her towards a vicar who doesn't, and mistakes every sign along the way. Her real flaw is that she only learns from the matches *she* arranged. She never sees the ones she prevented.
>
> **The bridge.** That's the recommender's original sin: it learns from clicks on what it chose to show. Log impressions, not just clicks, keep a little exploration, and remember that a system tuned only on its own past suggestions will grow more confident and more wrong, just like Emma, until reality corrects it.

#### Offline and near-line

**Ingest**Claims DB change-data-capture to the lake; click and "useful" events via Kafka

**Features**Feature store, online and offline in sync

**Train**Two-tower retriever and ranker

**Index**Item embeddings into ANN

#### Online, about 150 ms p99

**Query**Claim, user, filters

**Candidates**ANN + BM25, about 500

**Rank**GBDT or cross-encoder, top 50

**Re-rank**Diversity, permissions, freshness

**Serve + log**Impressions for training

- **Data ingestion.** Batch: claims and outcomes, via change-data-capture into Parquet. Streaming: impressions, clicks, "this helped" feedback, via Kafka. Log what was *shown*, not just what was clicked, or you can't learn from non-clicks.
- **Feature engineering.** Claim features (peril, amount bands, geography), text embeddings of notes (Chapters 7 and 12), behavioural features (what this adjuster opens), recency. A feature store gives point-in-time-correct training data and the same values online, which avoids training-serving skew.
- **Model selection.** Stage 1, retrieval: a two-tower model (query tower, item tower) trained with in-batch negatives, plus BM25 for exact identifiers. Stage 2, ranking: LightGBM with a LambdaMART objective, or a cross-encoder, over rich features. Stage 3, business re-ranking: MMR diversity, ACL filtering, de-duplication.
- **Online inference.** Precompute item embeddings, cache query embeddings, ANN (HNSW) in memory, fetch features in batch from the online store, and give each stage a latency budget with a fallback (popular or recent items) if a stage times out.
- **Cold start.** New claims have no interactions, so content features and text embeddings carry them. New users get segment defaults.

### The maths

    score(q, i) = ⟨f_θ(q), g_φ(i)⟩   L = −(1/B) Σ_b log [ exp(s_bb/τ) / Σ_j exp(s_bj/τ) ]

*The two-tower model with in-batch softmax: every other item in the batch is a free negative. Because the score is a dot product, it's ANN-searchable.*

    NDCG@k = DCG@k / IDCG@k,   DCG@k = Σᵢ (2^relᵢ − 1) / log₂(i + 1)

*Offline ranking quality. Online, measure click-through, time to resolution and "useful" rate.*

### The code

```python
# Chapter 8: two-tower retrieval with in-batch negatives, then top-k search
import numpy as np
rng = np.random.default_rng(8)
n_claims, d_in, d = 20_000, 32, 16
items = rng.normal(size=(n_claims, d_in))

W_q = rng.normal(size=(d_in, d)) / np.sqrt(d_in)   # query tower (one layer here)
W_i = rng.normal(size=(d_in, d)) / np.sqrt(d_in)   # item tower

def embed(x, W):
    e = x @ W
    return e / np.linalg.norm(e, axis=1, keepdims=True)   # unit vectors: dot = cosine

def in_batch_softmax_loss(q, i, tau=0.05):
    """Row b's positive is item b; the other items in the batch are its negatives."""
    logits = q @ i.T / tau
    logits -= logits.max(1, keepdims=True)
    log_p = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    return -np.mean(np.diag(log_p))

batch = rng.choice(n_claims, 256, replace=False)
queries = items[batch] + rng.normal(0, 0.3, size=(256, d_in))   # noisy "similar claim"
untrained = in_batch_softmax_loss(embed(queries, W_q), embed(items[batch], W_i))
aligned = in_batch_softmax_loss(embed(queries, W_i), embed(items[batch], W_i))
print(f"in-batch loss  untrained towers {untrained:.2f}   aligned towers {aligned:.2f}")

index = embed(items, W_i)                     # built offline, refreshed in batch
def top_k(query_vec, k=5):
    scores = index @ query_vec                # exact search; use HNSW/FAISS at scale
    top = np.argpartition(-scores, k)[:k]     # O(N) selection, not an O(N log N) sort
    return top[np.argsort(-scores[top])]

q = embed(items[[123]] + 0.05 * rng.normal(size=(1, d_in)), W_i)[0]
print("nearest claims to CLM-123:", top_k(q))
```

📄 [`code/18-search/c08_search.py`](../code/18-search/c08_search.py). Output when run:

    in-batch loss  untrained towers 13.43   aligned towers 0.04
    nearest claims to CLM-123: [  123 18103  2028 10191 13588]

### ⚖️ The trade-off card

**Why this**

Each stage spends effort where it matters: a cheap search across millions of items, then a careful ranking of a few hundred.

**Where it breaks**

- The system only learns from what it showed, so it should occasionally show something different.
- People click what's at the top regardless of quality.
- The fast first stage misses subtle matches, which is why the ranking stage exists.
- Search indexes that aren't kept up to date.

**How you'd know it's getting worse**

- Response time at each stage, and how often it falls back.
- Changes in the incoming data.
- Quality in testing versus how often users find results useful.
- An alert when real-world results drift away from test results.

#### ⚙️ The technical version, for the interview

**Why this**

A funnel lets each stage spend compute where it matters: cheap ANN over millions of items, then expensive models over hundreds. Two towers make retrieval a dot product, so it's indexable.

**Where it breaks**

- Feedback loops: the system only learns from what it showed, so log propensities and explore a little.
- Position bias in clicks.
- Two towers can't model fine query–item interactions, which is why the ranker exists.
- Stale indexes.

**How you'd know it's getting worse**

- System: p99 latency per stage, timeouts and fallback rate.
- Data: feature PSI, null rates, embedding drift.
- Model: offline recall@k and NDCG on a fresh holdout; online CTR and "useful" rate by segment.
- Alert on a widening gap between online and offline.

### 🎤 Say it in the room

> "I'd build a multi-stage funnel. Ingestion: batch change-data-capture of the catalogue and outcomes into the lake, plus streaming interaction events, including impressions, through Kafka. Features: content, text embeddings, behaviour and recency, served from a feature store so training and serving match. Models: a two-tower retriever trained with in-batch negatives, plus BM25, for about 500 candidates from an ANN index. Then a LightGBM LambdaMART or cross-encoder ranker, then business re-ranking for diversity and permissions. Online: precomputed embeddings, cached queries, per-stage latency budgets and fallbacks, about 150 ms at p99. Monitoring at three levels: system latency, data drift with PSI, and model quality with offline NDCG and online CTR by segment. And I'd watch for feedback loops, because a recommender only learns from what it chose to show."

### Follow-ups they'll ask

How do you handle 10× traffic?  
Shard the ANN index, replicate the ranker horizontally, cache popular queries, and degrade gracefully by skipping the expensive re-ranker under load.

How do you evaluate before going online?  
A time-based holdout with recall@k and NDCG, replaying logged traffic, then an A/B test with guardrails (Chapter 7).

---
[← Chapter 17](17-topk.md) · [Contents](../README.md#chapters) · [Chapter 19 →](19-docintel.md)
