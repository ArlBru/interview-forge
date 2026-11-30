[← Chapter 20](20-guardrails.md) · [Contents](../README.md#chapters) · [Chapter 22 →](22-rl.md)

# Chapter 21 · It worked last month: evaluating and debugging a RAG system

*Asked in: PwC · Stage 1 · Q7 · PwC · Stage 2 · Q4 · Accenture GenAI · R2 · Q10 · Accenture AI/ML · R2 · Q6 · Accenture AI/ML · R2 · Q7 · Apple · R2 · Q5 · Core-18 · Q14*

> How do you evaluate a RAG system and spot performance degradation in a pipeline that was previously working?

> Debug a RAG system whose answer quality dropped after new documents were added. Trace the issue across ingestion, retrieval, reranking, and generation.

> How can a graph database help in RAG evaluation? Design an evaluation pipeline to detect hallucinations and retrieval failures.

> How would you evaluate an LLM application and detect hallucinations?

> **📁 The case file · Chapter 21** · claims stage: **Investigate**
>
> **The business problem:** After 3,000 new 2027 policy wordings were loaded, adjusters said answers felt "off" and some quoted the 2026 wordings.
>
> **What this chapter builds:** A step-by-step way to find which part of the system caused the drop, using a fixed set of test questions with known answers, and a fix at the source (labelling each document with its policy year and removing near-duplicates).
>
> **Goes in → comes out:** A quality complaint → the cause found and a test that stops it recurring
>
> **Why it matters to Bernoulli Re:** Quality problems are caught by measurement, not by users losing trust.
>
> **Next:** Part III, Chapter 22: deciding what to do with a claim.
>
> **My update for the tech lead, in plain language:** *Answer quality dropped during the 2027 policy renewals. Using our fixed test questions, I traced it to old and new versions of documents competing in search, and fixed it at the source by labelling documents by year and removing near-duplicates. The test questions now run automatically on every change, so we'd catch a repeat early.*

In November, legal uploaded 3,000 renewal wordings for 2027. By Friday adjusters said answers felt "off", and some quoted 2026 clauses. Nothing in the code had changed. Everything in the data had. This is the most common way production RAG breaks, and the most common interview scenario.

![Ariadne's thread](../art/degradation.svg)

> **The muse: Ariadne's thread.** Theseus entered the Labyrinth to face the Minotaur. Ariadne gave him a ball of thread to unwind as he went, so he could trace his path back out. Courage got him in. The thread got him out.
>
> **The bridge.** Debugging a RAG regression is a walk through the Labyrinth: ingestion, retrieval, reranking, generation. Don't wander and guess. Unwind a thread: follow one known gold chunk through every stage and note where it disappears. The Minotaur always lives at the first stage where the thread goes slack.

### Evaluate each stage separately

| Stage      | Metric                                                                                                       | Needs                                                      |
|------------|--------------------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| Retrieval  | Recall@k, MRR, NDCG, context precision                                                                       | Golden questions with labelled source chunks               |
| Reranking  | Recall@context-k, rank of the gold chunk                                                                     | The same golden set                                        |
| Generation | Faithfulness (grounded in context), answer relevance, correctness against a reference, citation accuracy     | Reference answers; an LLM judge calibrated on human labels |
| Online     | Thumbs-down and escalation rate, "Not found" rate, latency, tokens per answer, top-1 similarity distribution | Logs of every request                                      |

    MRR = (1/|Q|) Σ 1 / rank_q   ·   PSI = Σ (aᵢ − eᵢ) ln(aᵢ / eᵢ)

*MRR rewards finding the gold chunk early. PSI on score or query distributions flags drift: above 0.25 is a significant shift.*

Frameworks such as RAGAS, DeepEval or TruLens compute these. The golden set and the per-stage breakdown are what make the numbers actionable. Run them in CI on every change to the parser, chunker, embedder, prompt or model, and nightly on a sample of real traffic, so degradation shows up as a red build rather than as complaints.

### Debugging: follow the gold chunk through the pipeline

Take golden questions that used to pass. For each one, record whether its correct chunk survives each stage, then compare with the last good snapshot of the index (Chapter 1's immutable snapshots pay for themselves here). The first stage where survival drops is where to look.

*Gold-chunk survival before → after the upload: retrieved@30 100% → 100%, reranked@5 100% → 73%, in prompt 100% → 55%, cited 100% → 55%.*

| Stage      | What new documents typically break                                                                                                                                                                                   | Check and fix                                                                                                     |
|------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| Ingestion  | Scanned PDFs with no text; a new template that breaks parsing; boilerplate pages; missing version and date metadata; a different chunker config; a **different embedding model version** mixed into the index        | Parse stats per batch, empty or short chunk counts, an embedding-version census, re-ingest with the pinned config |
| Retrieval  | Near-duplicates and superseded versions crowd the top k; generic text (tables of contents, T&Cs) matches everything; BM25 statistics shift; ANN recall falls as the index grows (ef_search too low); filters missing | Dedupe (MinHash), a "latest version" filter, MMR, ANN recall against exact search, raise ef_search                |
| Reranking  | Longer new chunks truncated at the reranker's maximum length; duplicates scored identically and filling the shortlist; shortlist too small                                                                           | Rank of the gold chunk before and after rerank, chunk-length check, dedupe before rerank                          |
| Generation | Context overflow and truncation; conflicting versions confuse the model; prompt doesn't mention recency; citations point to the old wording                                                                          | Prompt token counts, version-aware prompt ("prefer the latest effective date"), faithfulness on the failing set   |

### The code

```python
# Debugging a RAG regression: follow the gold chunk through every stage
from collections import Counter
import numpy as np
rng = np.random.default_rng(18)
STAGES = ["retrieved@30", "reranked@5", "in_prompt", "cited"]

def trace(golden, run):
    """For each question with a known gold chunk, record the last stage it survived."""
    survived = Counter()
    for q, gold in golden:
        out = run(q)
        for stage in STAGES:
            if gold not in out[stage]:
                break
            survived[stage] += 1
    return {s: survived[s] / len(golden) for s in STAGES}

def make_run(n_near_duplicates):
    """Simulated pipeline. After the new upload, superseded copies of old documents
    score almost as high as the gold chunk and crowd the reranker's top 5."""
    def run(q):
        gold = f"gold-{q}"
        pool = [f"noise-{q}-{i}" for i in range(40)]
        pool.insert(min(int(rng.geometric(0.4)) - 1, 39), gold)
        dupes = [f"dup-{q}-{i}" for i in range(n_near_duplicates)]
        retrieved = (dupes + pool)[:30]
        reranked = sorted(retrieved, key=lambda c: (not c.startswith(("gold", "dup")), rng.random()))[:5]
        prompt = reranked[:4]                         # context budget trims one more
        cited = [c for c in prompt if c == gold or rng.random() < 0.1]
        return dict(zip(STAGES, [retrieved, reranked, prompt, cited]))
    return run

golden = [(i, f"gold-{i}") for i in range(300)]
before, after = trace(golden, make_run(0)), trace(golden, make_run(6))
print(f"{'stage':>14}  before   after")
flagged = False
for s in STAGES:
    flag = not flagged and before[s] - after[s] > 0.2
    flagged |= flag
    print(f"{s:>14}  {before[s]:6.1%}  {after[s]:6.1%}{'  <- look here first' if flag else ''}")

def psi(expected, actual, bins=10):
    """Population Stability Index: > 0.25 is a significant shift."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected) + 1e-6
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

top1_last_month = rng.beta(8, 3, 2_000)          # top-1 retrieval similarity, logged daily
top1_this_week = rng.beta(6, 4, 2_000)
print(f"PSI of top-1 retrieval score: {psi(top1_last_month, top1_this_week):.2f}")

chunks = [{"embed_model": "e5-large-v2"}] * 900 + [{"embed_model": "bge-m3"}] * 100
print("embedding models in one index:", Counter(c["embed_model"] for c in chunks))
```

📄 [`code/21-degradation/c18_debug.py`](../code/21-degradation/c18_debug.py). Output when run:

             stage  before   after
      retrieved@30  100.0%  100.0%
        reranked@5  100.0%   73.3%  <- look here first
         in_prompt  100.0%   55.3%
             cited  100.0%   55.3%
    PSI of top-1 retrieval score: 0.88
    embedding models in one index: Counter({'e5-large-v2': 900, 'bge-m3': 100})

### How a graph database helps RAG evaluation

- **An answer key made of facts:** extract entity–relation triples from the sources once (reviewed by experts) into a graph (for example Neo4j). Extract triples from each generated answer and check them against the graph: a fact-level precision that catches wrong numbers a fluency judge misses.
- **Golden questions that need multi-hop reasoning:** walk 2–3-hop paths (policy → clause → exclusion) to generate questions whose answers span documents. These are exactly the cases flat retrieval fails.
- **Coverage and provenance:** which entities and relations are never retrieved or asked about? Which source nodes support each answer?
- **Consistency:** detect contradictory facts across document versions before users do.

```python
# A knowledge graph as an answer key for RAG evaluation
from collections import defaultdict

# Triples extracted once from the source documents (by an LLM or rules), reviewed by experts.
KG = [("Policy BRN-2026-H", "has_clause", "Clause 4.2(b)"),
      ("Clause 4.2(b)", "excludes", "gradual seepage"),
      ("Clause 4.2(b)", "unless", "notified within 14 days"),
      ("Policy BRN-2026-H", "underwritten_by", "Bernoulli Re"),
      ("Bernoulli Re", "regulated_by", "the PRA")]
out = defaultdict(list)
for s, p, o in KG:
    out[s].append((p, o))

def check(claims):
    """Fact precision: share of the answer's claimed triples that exist in the graph."""
    ok = [c for c in claims if c in KG]
    return len(ok) / len(claims), [c for c in claims if c not in KG]

def multi_hop_questions(start, hops=2):
    """Walk graph paths to generate golden questions that need 2+ documents to answer."""
    qs = []
    for p1, mid in out[start]:
        for p2, end in out[mid]:
            qs.append((f"What does the {p1.replace('_', ' ')} target of {start} {p2.replace('_', ' ')}?", end))
    return qs

answer_claims = [("Clause 4.2(b)", "excludes", "gradual seepage"),       # extracted from the RAG answer
                 ("Clause 4.2(b)", "unless", "notified within 30 days")]  # the hallucinated number
precision, bad = check(answer_claims)
print(f"fact precision {precision:.0%}; unsupported: {bad}")
for q, a in multi_hop_questions("Policy BRN-2026-H"):
    print("golden multi-hop:", q, "->", a)
```

📄 [`code/21-degradation/c30_graph_eval.py`](../code/21-degradation/c30_graph_eval.py). Output when run:

    fact precision 50%; unsupported: [('Clause 4.2(b)', 'unless', 'notified within 30 days')]
    golden multi-hop: What does the has clause target of Policy BRN-2026-H excludes? -> gradual seepage
    golden multi-hop: What does the has clause target of Policy BRN-2026-H unless? -> notified within 14 days
    golden multi-hop: What does the underwritten by target of Policy BRN-2026-H regulated by? -> the PRA

### ⚖️ The trade-off card

**Why this**

Measuring each stage against a fixed set of test questions turns "it feels worse" into a specific finding, and saved snapshots let us compare against the last version that worked.

**Where it breaks**

- The test questions go out of date when new types of document arrive, so add questions each time.
- If an AI model is used to mark answers, changing that model changes the marks, so keep it fixed.
- A small set of test questions gives jumpy results.

**How you'd know it's getting worse**

- Automatic quality checks before every change goes live.
- A few test questions run every night.
- Alerts when the kinds of questions or search results shift.
- 'Not found' and thumbs-down rates by document collection.

#### ⚙️ The technical version, for the interview

**Why this**

Per-stage metrics on a fixed golden set turn "it feels worse" into "reranker recall fell from 100% to 73% after the upload". Snapshots let you diff against the last good state.

**Where it breaks**

- A stale golden set: new document types have no questions in it. Add some with every new corpus.
- LLM judges drift when the judge model changes, so pin it and calibrate it.
- Small golden sets give noisy metrics.

**How you'd know it's getting worse**

- CI gates on recall@k and faithfulness.
- Nightly canary questions.
- PSI alerts on top-1 similarity and query embeddings.
- "Not found" and thumbs-down rates by document collection.

### 🎤 Say it in the room

> "I evaluate each stage separately on a golden set of real questions with labelled source chunks and reference answers. Retrieval gets recall@k and MRR. Reranking gets the rank of the gold chunk. Generation gets faithfulness, relevance, correctness and citation accuracy, using an LLM judge calibrated on human labels. That runs in CI on every pipeline change and nightly on live samples, alongside online signals like thumbs-down, not-found rate and the distribution of top-1 similarity, with PSI alerts. When quality drops after new documents, I trace the gold chunk stage by stage against the last good index snapshot. Ingestion: parse failures, missing metadata, mixed embedding versions. Retrieval: near-duplicates and old versions crowding the top k, ANN recall falling as the index grows. Reranking: truncation and duplicates. Generation: conflicting versions in context. Then I fix the first stage that drops, and add the failing questions to the golden set."

### Follow-ups they'll ask

Where does the golden set come from?  
Real user questions from logs, labelled by domain experts, plus synthetic questions generated from new documents and then reviewed. Refresh it with each new collection.

Can you trust an LLM as judge?  
Only once it's calibrated. Measure its agreement with human labels on a sample, pin the judge model, and use pairwise comparisons for subtle differences.

---
[← Chapter 20](20-guardrails.md) · [Contents](../README.md#chapters) · [Chapter 22 →](22-rl.md)
