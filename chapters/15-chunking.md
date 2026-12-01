[← Chapter 14](14-multimodal.md) · [Contents](../README.md#chapters) · [Chapter 16 →](16-embeddings.md)

# Chapter 15 · Chunking and embedding: where most RAG quality is won

*Asked in: PwC · Stage 2 · Q3 · Wipro · Round 1 · Q3 · Accenture GenAI · R1 · Q6 · Accenture GenAI · R2 · Q9 · Accenture AI/ML · R1 · Q4 · Accenture AI/ML · R1 · Q7 · Apple · R2 · Q2*

> Write Python for a document [chunking](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") and [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") pipeline, then justify the chunking strategy and retrieval approach.

> How do you decide chunk size and chunk [overlap](glossary.md#g-parentchild "Refinements to chunking. Overlap repeats a little text between neighbouring chunks so nothing is cut in half. Breadcrumbs attach the section title to each chunk. Parent–child retrieval searches small chunks but hands the AI the bigger section they came from.") in a [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") pipeline?

> Vector search vs [keyword search](glossary.md#g-semantic "Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results.") vs hybrid search? What are the different retrieval strategies?

> How would you improve retrieval [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.")? Why choose hybrid (BM25 + FAISS) over pure vector search?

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

New words in this chapter, explained in the glossary:[Chunking](glossary.md#g-chunk)[Embedding](glossary.md#g-embedding)[Parent–child retrieval, overlap and breadcrumbs](glossary.md#g-parentchild)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Search by meaning and keyword search (hybrid search)](glossary.md#g-semantic)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Large language model (LLM)](glossary.md#g-llm)[Token](glossary.md#g-token)[Label (outcome)](glossary.md#g-label)[Golden set (evaluation set)](glossary.md#g-golden)[Prompt and prompt engineering](glossary.md#g-prompt)[PII, ACLs, data residency and audit trail](glossary.md#g-pii)[Probability score and threshold (cut-off)](glossary.md#g-score)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[Precision and recall](glossary.md#g-precrec)[Reciprocal rank fusion (RRF)](glossary.md#g-rrf)[Fusion: early, late and cross-attention](glossary.md#g-fusion)[Calibration](glossary.md#g-calibration)[Vector database and index](glossary.md#g-vectordb)[Data leakage](glossary.md#g-leakage)[Query rewriting, multi-query and HyDE](glossary.md#g-hyde)[GQA and MQA (sharing the attention memory)](glossary.md#g-gqa)[Model routing](glossary.md#g-routing)[Knowledge graph and multi-hop questions](glossary.md#g-kg)[Cross-encoder and bi-encoder (two towers)](glossary.md#g-crossenc)[Reranker and top-k](glossary.md#g-rerank)[Parsing](glossary.md#g-parse)[Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)](glossary.md#g-ann)[Attention heads, layers and parameters](glossary.md#g-multihead)[Scaling, normalising, encoding and imputation](glossary.md#g-preprocessing)[API, service and rate limit](glossary.md#g-api)[Batching](glossary.md#g-batching)[Cosine similarity and dot product](glossary.md#g-cosine)[Caching](glossary.md#g-cache)[Hashing](glossary.md#g-hashing)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[GPU and CPU](glossary.md#g-gpu)[Idempotency](glossary.md#g-idempotency)[Tokenizer and BPE](glossary.md#g-bpe)[A/B test and shadow mode](glossary.md#g-abtest)

Our first chunker cut every 1,000 characters. One chunk ended with "Gradual seepage is excluded" and the next began "unless notified within 14 days". The retriever found the first half, and the [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") confidently told an adjuster the claim wasn't covered. Chunk boundaries are meaning boundaries, so choose them on purpose.

![The Bayeux Tapestry](../art/chunking.svg)

> **The muse: The Bayeux Tapestry.** The Bayeux Tapestry tells the Norman Conquest of 1066 across about 70 metres of embroidered linen. Nobody reads it in one go. It's divided into scenes, each with a short Latin caption stitched above it saying who and where, and the borders of neighbouring scenes flow into each other so the story never breaks.
>
> **The bridge.** That's the chunking recipe, embroidered nine centuries early. Cut at natural scene boundaries (headings, paragraphs), give every chunk its caption (section title and metadata), and let the seams overlap so no event is cut in half. A chunk should make sense if it's the only scene you see.

### The strategy, and why

> **💡 In plain words**
>
> How to cut documents into passages, and why each rule exists.
>
> **Follow the structure:** cut at headings, then paragraphs, then sentences, never mid-sentence, because authors already marked where ideas end. **Size of about 200–400 [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.")** (a few paragraphs), tested on known questions: smaller passages are found more precisely but lose context; larger ones carry more context but blur what the passage is about and cost more. **A small overlap** between neighbouring passages, plus the section title on each, so a condition that crosses a boundary isn't lost. **Tables split by rows**, with the column headings repeated on every piece, because a row of numbers without its headings is meaningless. **[Labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") on every passage** (document, page, section, version, date, who may see it), which make filtering and references possible. **Stable IDs**, so reprocessing a document updates passages instead of duplicating them.

- **Structure first.** Split on headings, then paragraphs, then sentences, never mid-sentence. Documents already tell you where ideas end.
- **Size: about 200–400 tokens**, tuned on a [golden set](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes."). Smaller is more precise to retrieve but loses context. Larger has more context but blurs the embedding and wastes [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") tokens.
- **Overlap of about 10–15%**, plus the section title carried into each piece, so a condition split across a boundary appears in both halves.
- **Tables split by rows**, with the header repeated in every piece. A row without its column names is noise.
- **Rich metadata**: doc, pages, section, version, date and [ACL](glossary.md#g-pii "Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when."). That's what makes filtering and citations possible.
- **Deterministic IDs** from content and position, so re-ingestion upserts instead of duplicating.

### Deciding size and overlap: an experiment, not a convention

> **💡 In plain words**
>
> Don't copy a passage size from a blog post; test it.
>
> **Start from the questions people ask.** Short factual lookups ("what's the [threshold](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it.")?") work best with small passages; questions that need several conditions work best with larger ones, or with small passages that pull in their whole section. **Respect the limits:** each passage must fit in the search model's maximum input, and the number of passages times their size must fit in the AI's budget. **Overlap:** too little and conditions get cut off; too much and the top results fill up with near-duplicates. 10–20% is typical.
>
> **Then measure:** try every combination of a few sizes and overlaps on your known questions, and pick the one that most often finds the right passage and gives [faithful](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading.") answers; if two tie, pick the cheaper one.

- **Start from the question type.** Factoid lookups ("what's the excess?") favour small chunks (128–256 tokens). Explanatory or multi-clause questions favour larger ones (512 or more), or parent–child retrieval.
- **Respect the limits.** Chunk size must fit the embedder's maximum input (often 512 tokens), and context k × chunk size must fit the LLM's token budget.
- **Overlap** insures against splitting a fact across a boundary. Too little and conditions get orphaned. Too much and you get duplicate hits filling the top k, plus more storage and embedding cost. 10–20% is the usual range, and it matters less if you split on sentence boundaries.
- **Then measure.** Grid-search size {256, 384, 512} × overlap {0, 10%, 20%} on the golden set. Pick by [recall@k](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.") and answer faithfulness, then by cost.

### The retrieval, and why

> **💡 In plain words**
>
> There are two kinds of question. Some are about meaning ("which companies mentioned supply problems?"), which search by meaning handles well. Others contain exact codes or references ("Clause 4.2(b)", a policy number), which search by meaning handles badly and keyword search handles well. So use both.
>
> The first formula is **BM25**, the standard keyword score. Read it as: a passage scores higher if it contains the question's words, especially rare words, with diminishing returns for repeating a word and a correction so long passages don't win just for being long.
>
> The second is **[reciprocal rank fusion](glossary.md#g-rrf "A simple way to combine two ranked lists (for example, from meaning search and keyword search) by giving each item points based on its position in each list, not on the two systems' incomparable scores.")**: combine the two result lists by position, not by score. A passage ranked 1st gets 1/(60+1), 2nd gets 1/(60+2), and so on; add up across both lists. The two systems' scores can't be compared directly, but their rankings can.

Insurance text has two kinds of query. "Is seepage covered?" is a paraphrase problem, which dense embeddings handle. "BRN-12345678" or "Clause 4.2(b)" is an exact-match problem, which dense embeddings handle badly and BM25 handles well. So use both and fuse by *rank*, because their scores aren't on comparable scales:

    BM25(q, d) = Σ_t IDF(t) · f(t,d)(k₁+1) / (f(t,d) + k₁(1 − b + b·|d|/avgdl))
     RRF(d) = Σ_{r ∈ retrievers} 1 / (k + rank_r(d)),   k = 60

*Reciprocal Rank [Fusion](glossary.md#g-fusion "Fusion is how a model combines different kinds of input, such as an image and some text. Early fusion mixes them at the very start, so the model treats them as one input. Late fusion processes each separately and only combines the conclusions at the end. Cross-attention is a middle way: the text side can 'look into' the image side whenever it needs to.") (Cormack et al., 2009): robust, needs no score [calibration](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?").*

### Vector versus keyword versus hybrid search

> **💡 In plain words**
>
> A side-by-side comparison. **Keyword search** matches exact words, giving more weight to rare ones; it's excellent for IDs, codes, names and section numbers, but misses synonyms. **Vector (meaning) search** matches meaning, so it handles rephrasing and other languages, but struggles with exact identifiers, numbers and negatives ("not covered"). **Hybrid** runs both and merges the results by rank: it handles the mixed questions real users ask, at the cost of maintaining two [indexes](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.") and tuning how they're combined.

|          | Keyword (BM25)                                                                                                                                                                                                          | Vector (dense)                       | Hybrid                              |
|----------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------|-------------------------------------|
| Matches  | Exact terms, weighted by rarity                                                                                                                                                                                         | Meaning, paraphrase, other languages | Both, fused by rank                 |
| Wins on  | IDs, codes, names, clause numbers, rare jargon                                                                                                                                                                          | Natural-language questions, synonyms | Mixed enterprise queries            |
| Fails on | Synonyms ("[leak](glossary.md#g-leakage "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.")" vs "escape of water") | Exact identifiers, negation, numbers | Costs two indexes and fusion tuning |

### Retrieval strategies

> **💡 In plain words**
>
> A toolbox of improvements, grouped by where they act.
>
> **On the question:** rewrite follow-ups into full questions; search with several phrasings; draft a hypothetical answer and search for passages like it ([HyDE](glossary.md#g-hyde "Techniques that improve a question before searching: rewriting a follow-up into a full question, searching with several phrasings, or (HyDE) having the AI draft a hypothetical answer and searching for passages similar to that.")); let the AI pull filters out of the question ("2026 reports, technology sector"); send different question types to different searches.
>
> **On the index:** combine keyword and meaning search; filter by labels; find small passages but return their whole section; store summaries or likely questions for each passage; build a map of entities and relationships for questions that need several steps (GraphRAG).
>
> **On the results:** re-rank carefully; prefer a varied set over near-duplicates (MMR); keep only the relevant sentences; remove duplicates.

- **Query side:** rewriting and condensing follow-ups (Chapter 25), [multi-query](glossary.md#g-gqa "Ways to shrink the KV cache. Normally each attention 'head' keeps its own notes; multi-query attention (MQA) makes all heads share one set, and grouped-query attention (GQA) makes small groups share.") (several phrasings, results unioned), HyDE (embed a hypothetical answer), self-query (the LLM extracts metadata filters: "2026 household policies"), [routing](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.") by query type.
- **Index side:** hybrid BM25 + dense, metadata filtering, parent–child (retrieve small, return the parent section), sentence-window, multi-vector (summaries or questions per chunk), graph-based retrieval (GraphRAG: entities and relations for [multi-hop](glossary.md#g-kg "A knowledge graph stores facts as links between things ('swap X is governed by agreement Y'). Multi-hop questions need several of these links chained together to answer.") questions).
- **Result side:** [cross-encoder](glossary.md#g-crossenc "Two ways to compare a question with a document. A bi-encoder (two towers) turns each into numbers separately and compares the numbers, which is fast enough for millions of documents. A cross-encoder reads the question and document together, which is far more accurate but too slow for more than a shortlist.") [reranking](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") (Chapter 17), MMR for diversity, contextual compression (keep only the relevant sentences), deduplication.

### Improving retrieval accuracy, in order of bang for buck

> **💡 In plain words**
>
> If search results are poor, try these in order, cheapest and most effective first:
>
> 1\. **Measure:** build a set of known questions, so every change produces a number, not an opinion. 2. **Fix how documents are read and cut**, where most problems start. 3. **Add keyword search** alongside meaning search, then a careful re-ranking step. 4. **Add labels** (version, date, product) and filter on them. 5. **Improve the questions:** rewrite follow-ups, search several phrasings. 6. **Try a better search model**, or train one on your own question–passage pairs. 7. **Tune the fast-search settings**, checking against exact search.

- Measure first: a golden set with recall@k and MRR, so every change is a number, not a feeling.
- Fix [parsing](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.") and chunking (Chapters 13 and 15): most "retrieval" failures start there.
- Add BM25 to make it hybrid, then a cross-encoder reranker.
- Add metadata (version, date, product) and filter on it.
- Rewrite queries: condense follow-ups, multi-query or HyDE for vague questions.
- Try a better or domain-fine-tuned embedder (train on your own query–passage pairs with hard negatives).
- Tune the [ANN](glossary.md#g-ann "Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast.") [parameters](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") (ef_search, nprobe) against exact search.

### Embedding generation in production

> **💡 In plain words**
>
> Practical habits for turning millions of passages into embeddings efficiently and safely: send them in large groups rather than one at a time; make sure none exceeds the model's maximum length; [standardise](glossary.md#g-preprocessing "Preparing data before modelling. Scaling or standardising puts numbers on comparable scales; encoding turns categories (like 'sector') into numbers; imputation fills in missing values sensibly.") the numbers if you compare by direction; skip any passage that hasn't changed (by fingerprinting its text); record which model and version made each embedding, so you never mix versions; respect the provider's [rate limits](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429)."); and design the job so that re-running it after a failure doesn't create duplicates.

[Batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") the texts (hundreds per call), count tokens and truncate to the model's limit, normalise vectors if using [cosine](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated."), [cache](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") by content [hash](glossary.md#g-hashing "A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets.") so unchanged chunks are never re-embedded, store the model name and version with every vector, use [async](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") calls with rate limiting for APIs or [GPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models.") batching for self-hosted models, and backfill in [idempotent](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.") jobs.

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
- Token counts are approximate until you use the model's own [tokenizer](glossary.md#g-bpe "A tokenizer splits text into tokens. Byte-pair encoding (BPE) is the usual method: it starts from single characters and repeatedly merges the most frequent pairs, so common words become one token and rare words are split into pieces.").

**How you'd know it's getting worse**

- Recall@k on a golden set whenever chunk size, overlap or parser changes.
- Chunk length distribution.
- Share of chunks under 20 tokens, which signals parse problems.
- Duplicate chunk IDs.

### 🎤 Say it in the room

> "I chunk on structure: headings, then paragraphs, then sentences, at about 300 tokens with 10–15% overlap and the section title carried along. Tables are split by rows with the header repeated. Every chunk carries doc, page, section, version and ACL metadata, and a deterministic ID so re-ingestion is idempotent. I chose that size by measuring recall@k on a golden set, not by convention. For retrieval I use hybrid search. Dense embeddings handle paraphrase, BM25 handles policy numbers and clause references, and I fuse them with reciprocal rank fusion because their scores aren't comparable. Then a cross-encoder reranks the top 30 down to the few that go into the prompt."

### Follow-ups they'll ask

Semantic chunking?  
It splits where consecutive sentence embeddings diverge. It can help unstructured text, but it costs embedding calls and the gains vary. I'd [A/B](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") it on the golden set rather than assume.

Why not one huge chunk per section?  
The embedding averages many ideas and matches nothing sharply, and you pay for irrelevant tokens. Retrieve small, read big (parent–child) gets both.

How do you handle updates?  
File hash → re-parse → deterministic chunk IDs → upsert changed chunks, delete orphans, and mark superseded versions so they can be filtered out.

---
[← Chapter 14](14-multimodal.md) · [Contents](../README.md#chapters) · [Chapter 16 →](16-embeddings.md)
