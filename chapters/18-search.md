[← Chapter 17](17-topk.md) · [Contents](../README.md#chapters) · [Chapter 19 →](19-docintel.md)

# Chapter 18 · "Show me claims like this one": search and recommendation at scale

*Asked in: AI Eng · Round 2 · Q2*

> Design a scalable recommendation or search system. Explain data ingestion, [feature](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") engineering, model selection, online inference, and [monitoring](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.").

> **📁 The case file · Chapter 18** · claims stage: **Investigate**
>
> **The business problem:** Adjusters want one button that shows the ten most similar past claims and how they ended.
>
> **What this chapter builds:** A similar-claims search: a fast first pass narrows millions of claims to a shortlist, a [more careful step](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") ranks it, and the system learns from which results adjusters actually find useful.
>
> **Goes in → comes out:** A new claim → similar past claims and their outcomes
>
> **Why it matters to Bernoulli Re:** Decisions are informed by how comparable cases were settled, making them faster and more consistent.
>
> **Next:** Chapter 19: the document platform.
>
> **My update for the tech lead, in plain language:** *I've built the 'show me similar past claims' search: a quick first pass to shortlist, then a careful ranking, and it learns from what users actually open. The risk is that it only ever shows what it already shows, so a small share of results is deliberately varied so it keeps learning.*

New words in this chapter, explained in the glossary:[Feature](glossary.md#g-feature)[Monitoring and alerts](glossary.md#g-monitoring)[Reranker and top-k](glossary.md#g-rerank)[Kafka, change-data-capture and Parquet](glossary.md#g-streaming)[Feature store and training-serving skew](glossary.md#g-featurestore)[Cross-encoder and bi-encoder (two towers)](glossary.md#g-crossenc)[Vector database and index](glossary.md#g-vectordb)[Embedding](glossary.md#g-embedding)[Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)](glossary.md#g-ann)[Search by meaning and keyword search (hybrid search)](glossary.md#g-semantic)[Batching](glossary.md#g-batching)[Training, validation and test data](glossary.md#g-split)[Decision trees, random forests and gradient boosting](glossary.md#g-trees)[PII, ACLs, data residency and audit trail](glossary.md#g-pii)[Caching](glossary.md#g-cache)[Observability, tracing, SLO and error budget](glossary.md#g-observability)[Fallback](glossary.md#g-fallback)[Kubernetes, autoscaling and replicas](glossary.md#g-k8s)[Ranking metrics: recall@k, NDCG, CTR](glossary.md#g-ndcg)[Softmax, sigmoid and logits](glossary.md#g-softmax)[Cosine similarity and dot product](glossary.md#g-cosine)[Latency](glossary.md#g-latency)[Drift](glossary.md#g-drift)[Exploration, propensity and inverse propensity weighting](glossary.md#g-exploration)[Bias and variance](glossary.md#g-biasvar)[p99 (the slowest 1%)](glossary.md#g-p99)[Drift tests: PSI and KS test](glossary.md#g-drifttests)[Precision and recall](glossary.md#g-precrec)[A/B test and shadow mode](glossary.md#g-abtest)[Guardrails](glossary.md#g-guardrails)

Adjusters asked for one button: open a claim, see the ten most similar past claims and how they ended. It's a search system and a recommender at the same time, and the design is the industry-standard funnel: cheap and wide first, expensive and precise last.

![Emma, the overconfident matchmaker](../art/search.svg)

> **The muse: Emma, the overconfident matchmaker.** Jane Austen's Emma Woodhouse is sure she knows who suits whom. She steers Harriet away from a farmer who loves her towards a vicar who doesn't, and mistakes every sign along the way. Her real flaw is that she only learns from the matches *she* arranged. She never sees the ones she prevented.
>
> **The bridge.** That's the recommender's original sin: it learns from clicks on what it chose to show. Log impressions, not just clicks, keep a little exploration, and remember that a system tuned only on its own past suggestions will grow more confident and more wrong, just like Emma, until reality corrects it.

#### Offline and near-line

**Ingest**Claims DB [change-data-capture](glossary.md#g-streaming "Data plumbing. Change-data-capture copies every change from a live database as it happens. Kafka is a system for streaming such events between systems. Parquet is an efficient file format for storing large tables for analysis, often in a 'data lake'.") to the lake; click and "useful" events via Kafka

**Features**[Feature store](glossary.md#g-featurestore "A feature store computes and stores model inputs once, so training and the live system use exactly the same values. Training-serving skew is when they differ, so the live model sees different inputs from what it learned on."), online and offline in sync

**Train**[Two-tower](glossary.md#g-crossenc "Two ways to compare a question with a document. A bi-encoder (two towers) turns each into numbers separately and compares the numbers, which is fast enough for millions of documents. A cross-encoder reads the question and document together, which is far more accurate but too slow for more than a shortlist.") retriever and ranker

**[Index](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.")**Item [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") into [ANN](glossary.md#g-ann "Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast.")

#### Online, about 150 ms p99

**Query**Claim, user, filters

**Candidates**ANN + [BM25](glossary.md#g-semantic "Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results."), about 500

**Rank**GBDT or cross-encoder, top 50

**Re-rank**Diversity, permissions, freshness

**Serve + log**Impressions for training

- **Data ingestion.** [Batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently."): claims and outcomes, via change-data-capture into Parquet. Streaming: impressions, clicks, "this helped" feedback, via Kafka. Log what was *shown*, not just what was clicked, or you can't learn from non-clicks.
- **Feature engineering.** Claim features (peril, amount bands, geography), text embeddings of notes (Chapters 7 and 12), behavioural features (what this adjuster opens), recency. A feature store gives point-in-time-correct [training data](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") and the same values online, which avoids training-serving skew.
- **Model selection.** Stage 1, retrieval: a two-tower model (query tower, item tower) trained with in-batch negatives, plus BM25 for exact identifiers. Stage 2, ranking: [LightGBM](glossary.md#g-trees "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.") with a LambdaMART objective, or a cross-encoder, over rich features. Stage 3, business re-ranking: MMR diversity, [ACL](glossary.md#g-pii "Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when.") filtering, de-duplication.
- **Online inference.** Precompute item embeddings, [cache](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") query embeddings, ANN (HNSW) in memory, fetch features in batch from the online store, and give each stage a [latency budget](glossary.md#g-observability "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it.") with a [fallback](glossary.md#g-fallback "A backup option the system switches to when the main one fails: another model, another provider or a saved answer.") (popular or recent items) if a stage times out.
- **[Cold start](glossary.md#g-k8s "Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up.").** New claims have no interactions, so content features and text embeddings carry them. New users get segment defaults.

### The maths

> **💡 In plain words**
>
> The first formula is the **two-tower** score: one model turns the question (or current case) into numbers, another turns each candidate item into numbers, and relevance is how well they line up. Because items can be turned into numbers in advance, millions can be searched quickly.
>
> The second is how it's trained: for each question in a batch, the right item should score higher than every other item in the batch, which act as free "wrong answers".
>
> **[NDCG](glossary.md#g-ndcg "Ways to measure a ranked list. Recall@k: is the right item somewhere in the top k? NDCG: are the best items near the top, with more credit for higher places? CTR (click-through rate): how often people click what's shown.")** measures ranking quality: relevant results count for more the higher they appear, and the score is divided by the best possible ranking so it runs from 0 to 1. In live use, measure what people do: clicks, how quickly they get what they need, and how often they mark results as useful.

    score(q, i) = ⟨f_θ(q), g_φ(i)⟩   L = −(1/B) Σ_b log [ exp(s_bb/τ) / Σ_j exp(s_bj/τ) ]

*The two-tower model with in-batch [softmax](glossary.md#g-softmax "A model's raw output scores are called logits. A sigmoid squashes a single score into a probability between 0 and 1. Softmax turns a list of scores into probabilities that add up to 1."): every other item in the batch is a free negative. Because the score is a [dot product](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated."), it's ANN-searchable.*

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

- [Response time](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") at each stage, and how often it falls back.
- Changes in the incoming data.
- Quality in testing versus how often users find results useful.
- An alert when real-world results [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") away from test results.

#### ⚙️ The technical version, for the interview

**Why this**

A funnel lets each stage spend compute where it matters: cheap ANN over millions of items, then expensive models over hundreds. Two towers make retrieval a dot product, so it's indexable.

**Where it breaks**

- Feedback loops: the system only learns from what it showed, so log [propensities](glossary.md#g-exploration "If a system only ever acts on its own choices, it never learns what would have happened otherwise. Exploration deliberately tries other options sometimes. Propensity is the probability the system chose an action; weighting outcomes by its inverse corrects for the system's own bias.") and explore a little.
- Position [bias](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.") in clicks.
- Two towers can't model fine query–item interactions, which is why the ranker exists.
- Stale indexes.

**How you'd know it's getting worse**

- System: [p99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") latency per stage, timeouts and fallback rate.
- Data: feature [PSI](glossary.md#g-drifttests "Statistics that measure how much a data distribution has changed. PSI (population stability index) compares the share of data in each band before and after. The KS test compares two distributions directly."), null rates, embedding drift.
- Model: offline [recall@k](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.") and NDCG on a fresh holdout; online CTR and "useful" rate by segment.
- Alert on a widening gap between online and offline.

### 🎤 Say it in the room

> "I'd build a multi-stage funnel. Ingestion: batch change-data-capture of the catalogue and outcomes into the lake, plus streaming interaction events, including impressions, through Kafka. Features: content, text embeddings, behaviour and recency, served from a feature store so training and serving match. Models: a two-tower retriever trained with in-batch negatives, plus BM25, for about 500 candidates from an ANN index. Then a LightGBM LambdaMART or cross-encoder ranker, then business re-ranking for diversity and permissions. Online: precomputed embeddings, cached queries, per-stage latency budgets and fallbacks, about 150 ms at p99. Monitoring at three levels: system latency, data drift with PSI, and model quality with offline NDCG and online CTR by segment. And I'd watch for feedback loops, because a recommender only learns from what it chose to show."

### Follow-ups they'll ask

How do you handle 10× traffic?  
Shard the ANN index, replicate the ranker horizontally, cache popular queries, and degrade gracefully by skipping the expensive re-ranker under load.

How do you evaluate before going online?  
A time-based holdout with recall@k and NDCG, replaying logged traffic, then an [A/B](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") test with [guardrails](glossary.md#g-guardrails "Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take.") (Chapter 7).

---
[← Chapter 17](17-topk.md) · [Contents](../README.md#chapters) · [Chapter 19 →](19-docintel.md)
