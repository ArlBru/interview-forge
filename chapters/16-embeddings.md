[← Chapter 15](15-chunking.md) · [Contents](../README.md#chapters) · [Chapter 17 →](17-topk.md)

# Chapter 16 · Choosing the embedding model and the vector database

*Asked in: PwC · Stage 1 · Q2 · Accenture AI/ML · R1 · Q6*

> How would you choose the right embedding model and vector database for an enterprise RAG system?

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

Procurement wanted a name: "Which is the best vector database?" The honest answer was "best for what?" An enterprise choice is mostly about constraints: data residency, permissions, existing platforms, operations staff. Benchmark scores come second.

![The map the size of the empire](../art/embeddings.svg)

> **The muse: The map the size of the empire.** In a one-paragraph story, Borges describes cartographers so devoted to exactness that they drew a map of the Empire at the size of the Empire, matching it point for point. It was perfectly accurate and completely useless, and later generations left it to rot in the desert.
>
> **The bridge.** An embedding is a map of meaning. Its value comes from what it leaves out. Choosing a model and a dimension is choosing a scale: 1,024 dimensions show more coastline, 256 fit in a pocket. The right map is the smallest one on which your questions can still find their way, and you find it by testing on your own golden set.

### The embedding model: criteria, in priority order

- **Retrieval quality on your data.** Public leaderboards (MTEB retrieval tasks) give you a shortlist. Your own golden set of 100–300 real questions with labelled source chunks gives the decision. Measure recall@k and nDCG.
- **Data governance.** Can the text leave your tenancy? If not: an open model you host (the bge, e5 and gte families) or a managed model in your own cloud region.
- **Languages and domain.** Multilingual policy wordings need a multilingual model. Legal and insurance jargon may justify fine-tuning on your own pairs.
- **Max input length** versus your chunk size, and **dimension** versus storage and latency. Matryoshka-trained models can be truncated to fewer dimensions with little loss.
- **Cost and throughput** for the initial backfill and for re-embedding. Changing model means re-embedding everything, so store the model version on every vector.

&nbsp;

    memory ≈ N_chunks × dim × bytes   e.g. 2M × 1,024 × 4 B ≈ 8.2 GB (float32) · 4.1 GB (fp16) · 2 GB (int8)

*Before HNSW graph overhead. Quantised vectors trade a little recall for a lot of memory.*

### How embeddings and vector databases actually work

    L = −log [ exp(sim(q, p⁺)/τ) / Σⱼ exp(sim(q, pⱼ)/τ) ]

*Embedding models are trained contrastively (InfoNCE): pull a query towards its matching passage, push it away from the others in the batch. Meaning becomes geometry, and similar texts become nearby vectors.*

- **HNSW** (the most common index): a multi-layer "small world" graph. Search starts on a sparse top layer, greedily hops towards the query, then descends to denser layers. ef_search sets how many candidates it keeps (recall against latency).
- **IVF:** cluster vectors into cells around centroids, then search only the nprobe nearest cells.
- **PQ (product quantisation):** compress each vector into short codes, so far more fit in memory, with approximate distances.
- A vector **database** wraps these indexes with metadata filtering, CRUD, persistence, replication and access control.

### The vector store: the shortlist and the trade-offs

| Option                                                         | Good when                                                                                               | Watch out for                                                                       |
|----------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| pgvector (Postgres)                                            | You already run Postgres, have up to tens of millions of vectors, and need ACL joins and transactions   | Tuning at large scale; hybrid search is DIY                                         |
| Enterprise search (Azure AI Search, Elasticsearch, OpenSearch) | You need hybrid search, filters, security integration (SSO, private networking) and existing ops skills | Cost tiers; vector features vary by version                                         |
| Purpose-built (Qdrant, Weaviate, Milvus, Pinecone)             | Very large scale, fast filtered ANN, multi-tenancy                                                      | One more system to secure and operate; managed SaaS raises data-residency questions |
| A library (FAISS, hnswlib)                                     | Prototypes, or an embedded read-only index                                                              | No persistence, filtering, updates or access control on its own                     |

The decision criteria: scale and p99 latency at your filter selectivity, hybrid search, **pre-filtering by ACL** without hurting recall, updates and deletes (right-to-be-forgotten), backups and disaster recovery, network isolation and encryption, and whether your team can run it at 3 a.m. Index type: HNSW for high recall in memory, IVF-PQ or DiskANN when memory is the constraint.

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
Build a second index in parallel, backfill, compare on the golden set, shadow traffic, switch with an alias, keep the old one for rollback. Never mix versions in one index.

Why does filtering hurt ANN?  
Post-filtering a top-k list can leave too few results. Pre-filtering can break graph navigation. Good engines do filtered traversal. Test at your real selectivity.

---
[← Chapter 15](15-chunking.md) · [Contents](../README.md#chapters) · [Chapter 17 →](17-topk.md)
