[← Chapter 14](14-multimodal.md) · [Contents](../README.md#chapters) · [Chapter 16 →](16-embeddings.md)

# Chapter 15 · Chunking and embedding: where most RAG quality is won

*Asked in: PwC · Stage 2 · Q3 · Wipro · Round 1 · Q3 · Accenture GenAI · R1 · Q6 · Accenture GenAI · R2 · Q9 · Accenture AI/ML · R1 · Q4 · Accenture AI/ML · R1 · Q7 · Apple · R2 · Q2*

> Write Python for a document chunking and embedding pipeline, then justify the chunking strategy and retrieval approach.

> How do you decide chunk size and chunk overlap in a RAG pipeline?

> Vector search vs keyword search vs hybrid search? What are the different retrieval strategies?

> How would you improve retrieval accuracy? Why choose hybrid (BM25 + FAISS) over pure vector search?

> **📁 The case file · Chapter 15** · claims stage: **Read**
>
> **The business problem:** A policy condition was split across two pieces of text, so the assistant read only half of it and gave a wrong answer.
>
> **What this chapter builds:** Rules for splitting documents into searchable passages along natural boundaries (sections and clauses), and a search that combines matching by meaning with exact matching of policy numbers and clause references.
>
> **Goes in → comes out:** Read documents → searchable passages that each make sense on their own
>
> **Why it matters to Bernoulli Re:** Most answer-quality problems start here; getting it right avoids answers based on half a clause.
>
> **Next:** Chapter 16: choosing the search technology.
>
> **My update for the tech lead, in plain language:** *A wrong answer came from a condition being cut in half when we split the documents. I now split along section and clause boundaries and combine two kinds of search, one by meaning and one by exact reference numbers. I tested the settings on a set of questions with known answers rather than picking them by convention.*

Our first chunker cut every 1,000 characters. One chunk ended with "Gradual seepage is excluded" and the next began "unless notified within 14 days". The retriever found the first half, and the LLM confidently told an adjuster the claim wasn't covered. Chunk boundaries are meaning boundaries, so choose them on purpose.

![The Bayeux Tapestry](../art/chunking.svg)

> **The muse: The Bayeux Tapestry.** The Bayeux Tapestry tells the Norman Conquest of 1066 across about 70 metres of embroidered linen. Nobody reads it in one go. It's divided into scenes, each with a short Latin caption stitched above it saying who and where, and the borders of neighbouring scenes flow into each other so the story never breaks.
>
> **The bridge.** That's the chunking recipe, embroidered nine centuries early. Cut at natural scene boundaries (headings, paragraphs), give every chunk its caption (section title and metadata), and let the seams overlap so no event is cut in half. A chunk should make sense if it's the only scene you see.

### The strategy, and why

- **Structure first.** Split on headings, then paragraphs, then sentences, never mid-sentence. Documents already tell you where ideas end.
- **Size: about 200–400 tokens**, tuned on a golden set. Smaller is more precise to retrieve but loses context. Larger has more context but blurs the embedding and wastes prompt tokens.
- **Overlap of about 10–15%**, plus the section title carried into each piece, so a condition split across a boundary appears in both halves.
- **Tables split by rows**, with the header repeated in every piece. A row without its column names is noise.
- **Rich metadata**: doc, pages, section, version, date and ACL. That's what makes filtering and citations possible.
- **Deterministic IDs** from content and position, so re-ingestion upserts instead of duplicating.

### Deciding size and overlap: an experiment, not a convention

- **Start from the question type.** Factoid lookups ("what's the excess?") favour small chunks (128–256 tokens). Explanatory or multi-clause questions favour larger ones (512 or more), or parent–child retrieval.
- **Respect the limits.** Chunk size must fit the embedder's maximum input (often 512 tokens), and context k × chunk size must fit the LLM's token budget.
- **Overlap** insures against splitting a fact across a boundary. Too little and conditions get orphaned. Too much and you get duplicate hits filling the top k, plus more storage and embedding cost. 10–20% is the usual range, and it matters less if you split on sentence boundaries.
- **Then measure.** Grid-search size {256, 384, 512} × overlap {0, 10%, 20%} on the golden set. Pick by recall@k and answer faithfulness, then by cost.

### The retrieval, and why

Insurance text has two kinds of query. "Is seepage covered?" is a paraphrase problem, which dense embeddings handle. "BRN-12345678" or "Clause 4.2(b)" is an exact-match problem, which dense embeddings handle badly and BM25 handles well. So use both and fuse by *rank*, because their scores aren't on comparable scales:

    BM25(q, d) = Σ_t IDF(t) · f(t,d)(k₁+1) / (f(t,d) + k₁(1 − b + b·|d|/avgdl))
     RRF(d) = Σ_{r ∈ retrievers} 1 / (k + rank_r(d)),   k = 60

*Reciprocal Rank Fusion (Cormack et al., 2009): robust, needs no score calibration.*

### Vector versus keyword versus hybrid search

|          | Keyword (BM25)                                 | Vector (dense)                       | Hybrid                              |
|----------|------------------------------------------------|--------------------------------------|-------------------------------------|
| Matches  | Exact terms, weighted by rarity                | Meaning, paraphrase, other languages | Both, fused by rank                 |
| Wins on  | IDs, codes, names, clause numbers, rare jargon | Natural-language questions, synonyms | Mixed enterprise queries            |
| Fails on | Synonyms ("leak" vs "escape of water")         | Exact identifiers, negation, numbers | Costs two indexes and fusion tuning |

### Retrieval strategies

- **Query side:** rewriting and condensing follow-ups (Chapter 25), multi-query (several phrasings, results unioned), HyDE (embed a hypothetical answer), self-query (the LLM extracts metadata filters: "2026 household policies"), routing by query type.
- **Index side:** hybrid BM25 + dense, metadata filtering, parent–child (retrieve small, return the parent section), sentence-window, multi-vector (summaries or questions per chunk), graph-based retrieval (GraphRAG: entities and relations for multi-hop questions).
- **Result side:** cross-encoder reranking (Chapter 17), MMR for diversity, contextual compression (keep only the relevant sentences), deduplication.

### Improving retrieval accuracy, in order of bang for buck

- Measure first: a golden set with recall@k and MRR, so every change is a number, not a feeling.
- Fix parsing and chunking (Chapters 13 and 15): most "retrieval" failures start there.
- Add BM25 to make it hybrid, then a cross-encoder reranker.
- Add metadata (version, date, product) and filter on it.
- Rewrite queries: condense follow-ups, multi-query or HyDE for vague questions.
- Try a better or domain-fine-tuned embedder (train on your own query–passage pairs with hard negatives).
- Tune the ANN parameters (ef_search, nprobe) against exact search.

### Embedding generation in production

Batch the texts (hundreds per call), count tokens and truncate to the model's limit, normalise vectors if using cosine, cache by content hash so unchanged chunks are never re-embedded, store the model name and version with every vector, use async calls with rate limiting for APIs or GPU batching for self-hosted models, and backfill in idempotent jobs.

### The code

```python
# Chunking + embedding + hybrid retrieval, in one honest file
import hashlib
import math
import re
from collections import Counter
import numpy as np

def n_tokens(text):                       # swap for the embedder's own tokenizer
    return int(len(text.split()) * 1.3)

def chunk_block(block, doc_id, max_tokens=250, overlap=40):
    """Structure-aware: split on headings, then paragraphs, then sentences.
    Tables are split by rows, with the header repeated in every piece."""
    if block["type"] == "table":
        lines = block["content"].split("\n"); head, sep, rows = lines[0], lines[1], lines[2:]
        pieces, cur = [], []
        for r in rows:
            if cur and n_tokens(" ".join([head, *cur, r])) > max_tokens:
                pieces.append("\n".join([head, sep, *cur])); cur = []
            cur.append(r)
        pieces.append("\n".join([head, sep, *cur]))
    else:
        sections = re.split(r"\n(?=Section \d+\.)", block["content"])   # your heading regex
        pieces = []
        for sec in sections:
            title = sec.split("\n", 1)[0]
            sents = re.split(r"(?<=[.!?])\s+", sec.replace("\n", " "))
            cur = []
            for s in sents:
                if cur and n_tokens(" ".join(cur + [s])) > max_tokens:
                    pieces.append(" ".join(cur))
                    tail = " ".join(cur).split()[-overlap:]          # carry context forward
                    cur = [title + " ...", " ".join(tail)]
                cur.append(s)
            pieces.append(" ".join(cur))
    return [{"id": hashlib.sha1(f"{doc_id}|{block['pages']}|{p}".encode()).hexdigest()[:12],
             "doc_id": doc_id, "pages": block["pages"], "type": block["type"], "text": p}
            for p in pieces if p.strip()]

class HybridIndex:
    """Dense vectors + BM25, fused with Reciprocal Rank Fusion."""
    def __init__(self, chunks, embed):
        self.chunks, self.embed = chunks, embed
        self.E = embed([c["text"] for c in chunks])                  # (n, d), unit norm
        self.docs = [re.findall(r"\w+", c["text"].lower()) for c in chunks]
        self.df = Counter(w for d in self.docs for w in set(d))
        self.avgdl = np.mean([len(d) for d in self.docs])

    def bm25(self, query, k1=1.5, b=0.75):
        N, q = len(self.docs), re.findall(r"\w+", query.lower())
        out = np.zeros(N)
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            for w in q:
                if w in tf:
                    idf = math.log(1 + (N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    out[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / self.avgdl))
        return out

    def search(self, query, k=5, rrf_k=60, filters=None):
        dense = self.E @ self.embed([query])[0]
        fused = np.zeros(len(self.chunks))
        for scores in (dense, self.bm25(query)):
            for rank, i in enumerate(np.argsort(-scores)):
                fused[i] += 1 / (rrf_k + rank + 1)                   # RRF: ranks, not raw scores
        ok = [i for i in np.argsort(-fused)
              if not filters or all(self.chunks[i].get(f) == v for f, v in filters.items())]
        return [self.chunks[i] for i in ok[:k]]

if __name__ == "__main__":
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=2**14, alternate_sign=False, norm="l2")
    embed = lambda texts: hv.transform(texts).toarray()   # stand-in: use a real embedding model
    doc = [{"type": "text", "pages": [3], "content":
            "Section 5. Exclusions\nLosses caused by gradual seepage are excluded unless the insured "
            "notified the insurer within 14 days of discovery. " * 6},
           {"type": "table", "pages": [1, 2], "content": "| Claim ID | Peril |\n| --- | --- |\n" +
            "\n".join(f"| CLM-{i:05d} | {['Flood', 'Fire'][i % 2]} |" for i in range(120))}]
    chunks = [c for b in doc for c in chunk_block(b, "bordereaux_q3")]
    idx = HybridIndex(chunks, embed)
    print(len(chunks), "chunks; every table chunk keeps its header:",
          all(c["text"].startswith("| Claim ID") for c in chunks if c["type"] == "table"))
    for hit in idx.search("Is gradual seepage covered?", k=2):
        print(hit["id"], hit["pages"], hit["text"][:60])
```

📄 [`code/15-chunking/c14_chunk_embed.py`](../code/15-chunking/c14_chunk_embed.py). Output when run:

    5 chunks; every table chunk keeps its header: True
    d170e11d9bc8 [3] Section 5. Exclusions Losses caused by gradual seepage are e
    20f81f8eaade [1, 2] | Claim ID | Peril |
    | --- | --- |
    | CLM-00000 | Flood |
    | C

The embedder here is a hashing stand-in so the file runs anywhere. Swap in a real model (sentence-transformers, or an embeddings API) behind the same `embed(texts)` function. At scale, the brute-force matrix product becomes an ANN index (Chapter 16).

### ⚖️ The trade-off card

**Why this**

Splitting along the document's own structure keeps each point whole. Combining search by meaning with exact matching finds both reworded questions and exact references, without having to compare two scoring systems.

**Where it breaks**

- Documents with no headings, like transcripts, need a different splitting rule.
- Some answers need a whole section, not one passage.
- Rules for spotting headings only work for known document layouts.

**How you'd know it's getting worse**

- How often the right passage is found, re-checked whenever the splitting rules change.
- The lengths of the passages produced.
- A rise in very short passages, which usually means documents were read badly.
- Duplicate passages.

#### ⚙️ The technical version, for the interview

**Why this**

Structure-aware chunks keep each claim of meaning intact. Hybrid retrieval with RRF covers both paraphrase and exact identifiers without having to calibrate two scoring systems against each other.

**Where it breaks**

- Documents with no structure, like transcripts: use semantic or sliding-window chunking.
- Answers that need a whole section: use parent–child retrieval.
- Heading regexes are template-specific.
- Token counts are approximate until you use the model's own tokenizer.

**How you'd know it's getting worse**

- Recall@k on a golden set whenever chunk size, overlap or parser changes.
- Chunk length distribution.
- Share of chunks under 20 tokens, which signals parse problems.
- Duplicate chunk IDs.

### 🎤 Say it in the room

> "I chunk on structure: headings, then paragraphs, then sentences, at about 300 tokens with 10–15% overlap and the section title carried along. Tables are split by rows with the header repeated. Every chunk carries doc, page, section, version and ACL metadata, and a deterministic ID so re-ingestion is idempotent. I chose that size by measuring recall@k on a golden set, not by convention. For retrieval I use hybrid search. Dense embeddings handle paraphrase, BM25 handles policy numbers and clause references, and I fuse them with reciprocal rank fusion because their scores aren't comparable. Then a cross-encoder reranks the top 30 down to the few that go into the prompt."

### Follow-ups they'll ask

Semantic chunking?  
It splits where consecutive sentence embeddings diverge. It can help unstructured text, but it costs embedding calls and the gains vary. I'd A/B it on the golden set rather than assume.

Why not one huge chunk per section?  
The embedding averages many ideas and matches nothing sharply, and you pay for irrelevant tokens. Retrieve small, read big (parent–child) gets both.

How do you handle updates?  
File hash → re-parse → deterministic chunk IDs → upsert changed chunks, delete orphans, and mark superseded versions so they can be filtered out.

---
[← Chapter 14](14-multimodal.md) · [Contents](../README.md#chapters) · [Chapter 16 →](16-embeddings.md)
