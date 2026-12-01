[← Chapter 15](15-chunking.md) · [Contents](../README.md#chapters) · [Chapter 17 →](17-topk.md)

# Chapter 16 · Choosing the embedding model and the vector database

*Asked in: PwC · Stage 1 · Q2 · Accenture AI/ML · R1 · Q6*

> How would you choose the right [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") model and [vector database](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.") for an enterprise [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") system?

> How do embeddings and vector databases work?

> **📁 The case file · Chapter 16** · claims stage: **Read**
>
> **The business problem:** Procurement wants to buy "the best" search database, and compliance wants access to sensitive documents restricted.
>
> **What this chapter builds:** Criteria for choosing the model that turns text into searchable numbers and the database that stores them, tested on Bernoulli Re's own questions, with each user's access rights applied before any results are returned.
>
> **Goes in → comes out:** Passages → a search index that respects who may see what
>
> **Why it matters to Bernoulli Re:** Avoids an expensive purchase that doesn't fit, and keeps confidential documents protected.
>
> **Next:** Chapter 17: how many passages to use per answer.
>
> **My update for the tech lead, in plain language:** *I've tested the search options on our own questions rather than relying on public rankings, and chosen the one that performs best at a cost we can run. Access rights are applied before results are returned, so nobody sees documents they're not entitled to. I'd like security to review that part before launch.*

New words in this chapter, explained in the glossary:[Embedding](glossary.md#g-embedding)[Vector database and index](glossary.md#g-vectordb)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[PII, ACLs, data residency and audit trail](glossary.md#g-pii)[Precision and recall](glossary.md#g-precrec)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Golden set (evaluation set)](glossary.md#g-golden)[Label (outcome)](glossary.md#g-label)[Chunking](glossary.md#g-chunk)[Ranking metrics: recall@k, NDCG, CTR](glossary.md#g-ndcg)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Latency](glossary.md#g-latency)[Throughput](glossary.md#g-throughput)[Quantisation and distillation](glossary.md#g-quantisation)[Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)](glossary.md#g-ann)[Batching](glossary.md#g-batching)[Clustering and anomaly detection](glossary.md#g-clustering)[Search by meaning and keyword search (hybrid search)](glossary.md#g-semantic)[Feature](glossary.md#g-feature)[p99 (the slowest 1%)](glossary.md#g-p99)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[A/B test and shadow mode](glossary.md#g-abtest)[Rollback, blue-green and canary releases](glossary.md#g-rollback)[Reranker and top-k](glossary.md#g-rerank)

Procurement wanted a name: "Which is the best vector database?" The honest answer was "best for what?" An enterprise choice is mostly about constraints: [data residency](glossary.md#g-pii "Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when."), permissions, existing platforms, operations staff. Benchmark scores come second.

![The map the size of the empire](../art/embeddings.svg)

> **The muse: The map the size of the empire.** In a one-paragraph story, Borges describes cartographers so devoted to exactness that they drew a map of the Empire at the size of the Empire, matching it point for point. It was perfectly accurate and completely useless, and later generations left it to rot in the desert.
>
> **The bridge.** An embedding is a map of meaning. Its value comes from what it leaves out. Choosing a model and a dimension is choosing a scale: 1,024 dimensions show more coastline, 256 fit in a pocket. The right map is the smallest one on which your questions can still find their way, and you find it by testing on your own golden set.

### The embedding model: criteria, in priority order

> **💡 In plain words**
>
> How to choose the model that turns text into searchable numbers, most important first.
>
> 1\. **Does it find the right passages for *your* questions?** Public rankings give a shortlist; your own few hundred real questions decide. 2. **Data rules:** if documents may not leave the company's own systems, you need a model you host yourself or one running in your own cloud region. 3. **Languages and jargon:** foreign-language documents need a multilingual model; specialist vocabulary may justify extra training. 4. **Limits and size:** the model's maximum input must fit your passages, and longer number lists cost more to store and search. 5. **Cost:** processing everything once, and again every time you change model, because you can't mix versions.
>
> The formula estimates storage: number of passages × numbers per passage × bytes per number. Two million passages take about 8 GB at full [precision](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged."), or 2 GB stored more compactly, at a small cost in [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.").

- **Retrieval quality on your data.** Public leaderboards (MTEB retrieval tasks) give you a shortlist. Your own [golden set](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.") of 100–300 real questions with [labelled](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") source [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") gives the decision. Measure recall@k and [nDCG](glossary.md#g-ndcg "Ways to measure a ranked list. Recall@k: is the right item somewhere in the top k? NDCG: are the best items near the top, with more credit for higher places? CTR (click-through rate): how often people click what's shown.").
- **Data governance.** Can the text leave your tenancy? If not: an open model you host (the bge, e5 and gte families) or a managed model in your own cloud region.
- **Languages and domain.** Multilingual policy wordings need a multilingual model. Legal and insurance jargon may justify [fine-tuning](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") on your own pairs.
- **Max input length** versus your chunk size, and **dimension** versus storage and [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer."). Matryoshka-trained models can be truncated to fewer dimensions with little loss.
- **Cost and [throughput](glossary.md#g-throughput "How many requests a system can handle in a given time.")** for the initial backfill and for re-embedding. Changing model means re-embedding everything, so store the model version on every vector.

&nbsp;

    memory ≈ N_chunks × dim × bytes   e.g. 2M × 1,024 × 4 B ≈ 8.2 GB (float32) · 4.1 GB (fp16) · 2 GB (int8)

*Before [HNSW](glossary.md#g-ann "Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast.") graph overhead. Quantised vectors trade a little recall for a lot of memory.*

### How embeddings and vector databases actually work

> **💡 In plain words**
>
> **How the model learns meaning.** It's trained on pairs of questions and their correct passages. The formula is the training score: make the question's similarity to its own passage large compared with its similarity to all the other passages in the [batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently."). Repeat millions of times and similar meanings end up as nearby points.
>
> **How fast search works.** **HNSW** builds a multi-level network of links between neighbouring points. A search starts on a sparse top level, jumps towards the question, then drops to more detailed levels, like finding a street by first picking the country, then the city, then the district. A setting decides how many candidates to keep at each step: more is more accurate but slower. **IVF** groups the points into areas and searches only the nearest few. **PQ** compresses each list of numbers into a short code so many more fit in memory, at some loss of precision.
>
> A vector database wraps these with filtering, updates, saving to disk, copies and access control.

    L = −log [ exp(sim(q, p⁺)/τ) / Σⱼ exp(sim(q, pⱼ)/τ) ]

*Embedding models are trained contrastively (InfoNCE): pull a query towards its matching passage, push it away from the others in the batch. Meaning becomes geometry, and similar texts become nearby vectors.*

- **HNSW** (the most common index): a multi-layer "small world" graph. Search starts on a sparse top layer, greedily hops towards the query, then descends to denser layers. ef_search sets how many candidates it keeps (recall against latency).
- **IVF:** [cluster](glossary.md#g-clustering "Clustering groups similar cases together without being told the groups. Anomaly detection finds cases that don't fit any normal pattern.") vectors into cells around centroids, then search only the nprobe nearest cells.
- **PQ (product quantisation):** compress each vector into short codes, so far more fit in memory, with approximate distances.
- A vector **database** wraps these indexes with metadata filtering, CRUD, persistence, replication and access control.

### The vector store: the shortlist and the trade-offs

> **💡 In plain words**
>
> Four kinds of option, in plain terms. **An add-on to your existing database** (pgvector for Postgres): simplest if you already run it and have up to tens of millions of passages. **Enterprise search products**: good if you need keyword and meaning search together, plus company security integration. **Specialist vector databases**: for very large scale and fast filtered search, but one more system to secure and run. **A software library**: fine for prototypes, but lacks saving, filtering, updates and security on its own.
>
> How to decide: speed at your scale with your filters; keyword plus meaning search; filtering by access rights without losing results; deleting documents when they must be withdrawn; backups and recovery; network security; and, honestly, whether your team can fix it at 3 a.m.

| Option                                                         | Good when                                                                                               | Watch out for                                                                                                                                                                                                                                   |
|----------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| pgvector (Postgres)                                            | You already run Postgres, have up to tens of millions of vectors, and need ACL joins and transactions   | Tuning at large scale; [hybrid search](glossary.md#g-semantic "Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results.") is DIY |
| Enterprise search (Azure AI Search, Elasticsearch, OpenSearch) | You need hybrid search, filters, security integration (SSO, private networking) and existing ops skills | Cost tiers; vector [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") vary by version                                |
| Purpose-built (Qdrant, Weaviate, Milvus, Pinecone)             | Very large scale, fast filtered ANN, multi-tenancy                                                      | One more system to secure and operate; managed SaaS raises data-residency questions                                                                                                                                                             |
| A library (FAISS, hnswlib)                                     | Prototypes, or an embedded read-only index                                                              | No persistence, filtering, updates or access control on its own                                                                                                                                                                                 |

The decision criteria: scale and [p99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") latency at your filter selectivity, hybrid search, **pre-filtering by ACL** without hurting recall, updates and deletes (right-to-be-forgotten), backups and disaster recovery, network isolation and encryption, and whether your team can run it at 3 a.m. Index type: HNSW for high recall in memory, IVF-PQ or DiskANN when memory is the constraint.

### ⚖️ The trade-off card

**Why this**

Choose the model by testing it on our own questions within the security rules, and use the database our platform team already secures unless measurements show it can't cope.

**Where it breaks**

- Models that top public rankings can do poorly on our industry's language.
- Heavy access filtering can make fast search miss results.
- Switching to a newer model means re-processing every document.
- Getting locked in to one supplier.

**How you'd know it's getting worse**

- How often the right passage is found, per model version.
- Whether the fast search still finds what a slow, exhaustive search finds.
- Response times as the library grows.
- Old and new versions of the model mixed in one index.

#### ⚙️ The technical version, for the interview

**Why this**

Decide on a golden-set bake-off inside the governance limits, and default to the store your platform team already secures, unless measured scale or latency rules it out.

**Where it breaks**

- Leaderboard winners can underperform on insurance jargon.
- Heavy metadata filters can wreck ANN recall.
- A model upgrade means a full re-embed and a dual-index migration.
- Vendor lock-in.

**How you'd know it's getting worse**

- Recall@k on the golden set per model version.
- ANN recall versus exact search on a sample.
- p99 latency as the index grows.
- Mixed embedding versions in one index (Chapter 21).

### 🎤 Say it in the room

> "For the embedder I start from constraints: can data leave the tenancy, which languages, what chunk length. That gives a shortlist, using MTEB retrieval scores as a hint. Then I decide on our own golden set of real questions with labelled sources, measuring recall@k and nDCG, and I weigh dimension against storage, latency and cost, because 2 million 1,024-dimension vectors is about 8 GB in float32. I version the model on every vector, since changing it means re-embedding. For the store, I prefer what the platform team already runs and secures, pgvector or an enterprise search service with hybrid search and ACL filtering, unless benchmarks at our scale and filter selectivity say otherwise. Then purpose-built options like Qdrant or Milvus. The deciding factors are filtered-search recall, p99 latency, security integration and operability, not raw speed on a benchmark."

### Follow-ups they'll ask

How do you migrate to a new embedding model?  
Build a second index in [parallel](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply."), backfill, compare on the golden set, [shadow](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") traffic, switch with an alias, keep the old one for [rollback](glossary.md#g-rollback "Safe ways to release changes. A canary sends a small share of traffic to the new version first. Blue-green keeps the old version running alongside so traffic can switch back instantly. A rollback returns to the previous version."). Never mix versions in one index.

Why does filtering hurt ANN?  
Post-filtering a [top-k](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") list can leave too few results. Pre-filtering can break graph navigation. Good engines do filtered traversal. Test at your real selectivity.

---
[← Chapter 15](15-chunking.md) · [Contents](../README.md#chapters) · [Chapter 17 →](17-topk.md)
