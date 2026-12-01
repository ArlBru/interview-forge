[← Chapter 20](20-guardrails.md) · [Contents](../README.md#chapters) · [Chapter 22 →](22-rl.md)

# Chapter 21 · It worked last month: evaluating and debugging a RAG system

*Asked in: PwC · Stage 1 · Q7 · PwC · Stage 2 · Q4 · Accenture GenAI · R2 · Q10 · Accenture AI/ML · R2 · Q6 · Accenture AI/ML · R2 · Q7 · Apple · R2 · Q5 · Core-18 · Q14*

> How do you evaluate a [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") system and spot performance degradation in a pipeline that was previously working?

> Debug a RAG system whose answer quality dropped after new documents were added. Trace the issue across ingestion, retrieval, [reranking](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top."), and generation.

> How can a graph database help in RAG evaluation? Design an evaluation pipeline to detect [hallucinations](glossary.md#g-hallucination "When an AI model states something false with confidence, often a plausible-sounding detail it made up.") and retrieval failures.

> How would you evaluate an [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") application and detect hallucinations?

> **📁 The case file · Chapter 21** · claims stage: **Investigate**
>
> **The business problem:** After 3,000 new 2027 policy wordings were loaded, adjusters said answers felt "off" and some quoted the 2026 wordings.
>
> **What this chapter builds:** A step-by-step way to find which part of the system caused the drop, using a [fixed set of test questions](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.") with known answers, and a fix at the source (labelling each document with its policy year and removing near-duplicates).
>
> **Goes in → comes out:** A quality complaint → the cause found and a test that stops it recurring
>
> **Why it matters to Bernoulli Re:** Quality problems are caught by measurement, not by users losing trust.
>
> **Next:** Part III, Chapter 22: deciding what to do with a claim.
>
> **My update for the tech lead, in plain language:** *Answer quality dropped during the 2027 policy renewals. Using our fixed test questions, I traced it to old and new versions of documents competing in search, and fixed it at the source by labelling documents by year and removing near-duplicates. The test questions now run automatically on every change, so we'd catch a repeat early.*

New words in this chapter, explained in the glossary:[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Reranker and top-k](glossary.md#g-rerank)[Hallucination](glossary.md#g-hallucination)[Large language model (LLM)](glossary.md#g-llm)[Golden set (evaluation set)](glossary.md#g-golden)[Reinforcement learning, reward and policy](glossary.md#g-rl)[Drift tests: PSI and KS test](glossary.md#g-drifttests)[Precision and recall](glossary.md#g-precrec)[Ranking metrics: recall@k, NDCG, CTR](glossary.md#g-ndcg)[Label (outcome)](glossary.md#g-label)[Chunking](glossary.md#g-chunk)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Calibration](glossary.md#g-calibration)[Latency](glossary.md#g-latency)[Token](glossary.md#g-token)[Drift](glossary.md#g-drift)[CI/CD, tests and regression suites](glossary.md#g-cicd)[Parsing](glossary.md#g-parse)[Prompt and prompt engineering](glossary.md#g-prompt)[Dataset and snapshot](glossary.md#g-dataset)[Batching](glossary.md#g-batching)[Vector database and index](glossary.md#g-vectordb)[Embedding](glossary.md#g-embedding)[Search by meaning and keyword search (hybrid search)](glossary.md#g-semantic)[Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)](glossary.md#g-ann)[Vanishing and exploding gradients, numerical stability](glossary.md#g-vanishing)[Knowledge graph and multi-hop questions](glossary.md#g-kg)[Monitoring and alerts](glossary.md#g-monitoring)[Deployment, container and Docker](glossary.md#g-deploy)

In November, legal uploaded 3,000 renewal wordings for 2027. By Friday adjusters said answers felt "off", and some quoted 2026 clauses. Nothing in the code had changed. Everything in the data had. This is the most common way production RAG breaks, and the most common interview scenario.

![Ariadne's thread](../art/degradation.svg)

> **The muse: Ariadne's thread.** Theseus entered the Labyrinth to face the Minotaur. Ariadne gave him a ball of thread to unwind as he went, so he could trace his path back out. Courage got him in. The thread got him out.
>
> **The bridge.** Debugging a RAG regression is a walk through the Labyrinth: ingestion, retrieval, reranking, generation. Don't wander and guess. Unwind a thread: follow one known gold chunk through every stage and note where it disappears. The Minotaur always lives at the first stage where the thread goes slack.

### Evaluate each stage separately

> **💡 In plain words**
>
> Don't just ask "is the final answer good?"; measure each stage, so you know where a problem lives.
>
> **Search:** is the right passage found, and how high? **Re-ranking:** does it survive the shortlist, and does it move up? **Answer writing:** does the answer stick to its sources, answer the question, match the reference answer and cite correctly? **Live use:** thumbs-down, "not found" rate, speed, cost per answer, and whether the pattern of search scores is shifting.
>
> Two formulas: **MRR** [rewards](glossary.md#g-rl "Learning to make a sequence of decisions by trying actions and seeing their results. The reward is the score for each outcome; the policy is the learned rule for what to do in each situation.") finding the right passage early (1st place scores 1, 2nd scores ½, 3rd ⅓…). **[PSI](glossary.md#g-drifttests "Statistics that measure how much a data distribution has changed. PSI (population stability index) compares the share of data in each band before and after. The KS test compares two distributions directly.")** measures how much a distribution has shifted between two periods; above 0.25 is a significant change. Run these checks automatically on every change and nightly on real traffic, so a decline shows up as a failed check, not as complaints.

| Stage      | Metric                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Needs                                                                                                                                                                                                                                                                                       |
|------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Retrieval  | [Recall@k](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged."), MRR, [NDCG](glossary.md#g-ndcg "Ways to measure a ranked list. Recall@k: is the right item somewhere in the top k? NDCG: are the best items near the top, with more credit for higher places? CTR (click-through rate): how often people click what's shown."), context precision                                                                      | Golden questions with [labelled](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") source [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") |
| Reranking  | Recall@context-k, rank of the gold chunk                                                                                                                                                                                                                                                                                                                                                                                                                                                                | The same golden set                                                                                                                                                                                                                                                                         |
| Generation | [Faithfulness](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading.") (grounded in context), answer relevance, correctness against a reference, citation [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") | Reference answers; an LLM judge [calibrated](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") on human labels                                                                                |
| Online     | Thumbs-down and escalation rate, "Not found" rate, [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer."), [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") per answer, top-1 similarity distribution                                                                                                                               | Logs of every request                                                                                                                                                                                                                                                                       |

    MRR = (1/|Q|) Σ 1 / rank_q   ·   PSI = Σ (aᵢ − eᵢ) ln(aᵢ / eᵢ)

*MRR rewards finding the gold chunk early. PSI on score or query distributions flags [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable."): above 0.25 is a significant shift.*

Frameworks such as RAGAS, DeepEval or TruLens compute these. The golden set and the per-stage breakdown are what make the numbers actionable. Run them in [CI](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.") on every change to the [parser](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order."), chunker, embedder, [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") or model, and nightly on a sample of real traffic, so degradation shows up as a red build rather than as complaints.

### Debugging: follow the gold chunk through the pipeline

> **💡 In plain words**
>
> A detective method. Take test questions that used to be answered correctly. For each, track whether its correct passage survives each stage (found, re-ranked, used in the answer), and compare with the last [snapshot](glossary.md#g-dataset "A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards.") that worked. **The first stage where it starts getting lost is the culprit.**
>
> The table lists typical culprits when a [batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") of new documents arrives. **Loading:** scanned pages with no text, a new layout that breaks reading, missing dates, or a different model version mixed in. **Search:** near-duplicates and old versions crowding the top results, or generic text that matches everything. **Re-ranking:** new passages too long to read fully, or duplicates filling the shortlist. **Answering:** too much text, conflicting versions, or no instruction to prefer the latest. Each row has its check and fix.

Take golden questions that used to pass. For each one, record whether its correct chunk survives each stage, then compare with the last good snapshot of the [index](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.") (Chapter 1's immutable snapshots pay for themselves here). The first stage where survival drops is where to look.

*Gold-chunk survival before → after the upload: retrieved@30 100% → 100%, reranked@5 100% → 73%, in prompt 100% → 55%, cited 100% → 55%.*

| Stage      | What new documents typically break                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Check and fix                                                                                                     |
|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| Ingestion  | Scanned PDFs with no text; a new template that breaks parsing; boilerplate pages; missing version and date metadata; a different chunker config; a **different [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") model version** mixed into the index                                                                                                                                                                                                                                                                                                                                                                        | Parse stats per batch, empty or short chunk counts, an embedding-version census, re-ingest with the pinned config |
| Retrieval  | Near-duplicates and superseded versions crowd the top k; generic text (tables of contents, T&Cs) matches everything; [BM25](glossary.md#g-semantic "Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results.") statistics shift; [ANN](glossary.md#g-ann "Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast.") recall falls as the index grows (ef_search too low); filters missing | Dedupe (MinHash), a "latest version" filter, MMR, ANN recall against exact search, raise ef_search                |
| Reranking  | Longer new chunks truncated at the reranker's maximum length; duplicates scored identically and filling the shortlist; shortlist too small                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Rank of the gold chunk before and after rerank, chunk-length check, dedupe before rerank                          |
| Generation | Context [overflow](glossary.md#g-vanishing "Problems in training deep networks. Vanishing gradients: the learning signal shrinks to nothing on its way back through the layers. Exploding: it grows out of control. Numerical stability means calculating in ways that don't break on very large or tiny numbers.") and truncation; conflicting versions confuse the model; prompt doesn't mention recency; citations point to the old wording                                                                                                                                                                                                                                                                                                        | Prompt token counts, version-aware prompt ("prefer the latest effective date"), faithfulness on the failing set   |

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

> **💡 In plain words**
>
> A graph stores facts as links: "Claim X → made under → Policy Y → contains → Clause Z". It helps evaluation in four ways.
>
> **An answer key of facts:** extract the facts in each answer and check them against the graph, catching wrong numbers that a fluent-sounding answer hides. **Harder test questions:** follow two or three links to create questions whose answers span several documents, exactly where simple search fails. **Coverage:** see which facts are never retrieved or asked about. **Consistency:** spot contradictions between document versions before users do.
>
> Rosa's version: a family tree of her suppliers, so she can check claims like "the flour in the rye loaf comes from the northern mill" link by link.

- **An answer key made of facts:** extract entity–relation triples from the sources once (reviewed by experts) into a graph (for example Neo4j). Extract triples from each generated answer and check them against the graph: a fact-level precision that catches wrong numbers a fluency judge misses.
- **Golden questions that need [multi-hop](glossary.md#g-kg "A knowledge graph stores facts as links between things ('swap X is governed by agreement Y'). Multi-hop questions need several of these links chained together to answer.") reasoning:** walk 2–3-hop paths (policy → clause → exclusion) to generate questions whose answers span documents. These are exactly the cases flat retrieval fails.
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
- [Alerts](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") when the kinds of questions or search results shift.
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
- Nightly [canary](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.") questions.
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
