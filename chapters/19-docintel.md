[← Chapter 18](18-search.md) · [Contents](../README.md#chapters) · [Chapter 20 →](20-guardrails.md)

# Chapter 19 · A document intelligence system that cites its sources

*Asked in: PwC · Stage 2 · Q2 · Wipro · Round 2 · Q2 · Accenture GenAI · R2 · Q8 · Accenture AI/ML · R2 · Q1 · Apple · R2 · Q1*

> Design an enterprise document intelligence system that [processes](glossary.md#g-threads "Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async.") PDFs, extracts information, and answers questions with source citations.

> How would you build a production-ready [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") app for thousands of documents?

> Design an enterprise-grade RAG application, or an architecture for a GenAI application, handling thousands of [concurrent](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") queries.

> **📁 The case file · Chapter 19** · claims stage: **Investigate**
>
> **The business problem:** Compliance wants every number taken from documents to be traceable to its source, and the system must handle the full document library.
>
> **What this chapter builds:** A document platform that extracts key facts (claim number, cause of loss, amount paid) together with the exact quote and page they came from, checks them automatically, sends anything doubtful to a person, and logs every question and answer.
>
> **Goes in → comes out:** The document library → a searchable database of facts, each with its source
>
> **Why it matters to Bernoulli Re:** Every figure can be audited back to the page it came from, which satisfies compliance and regulators.
>
> **Next:** Chapter 20: protecting it from tampered documents.
>
> **My update for the tech lead, in plain language:** *The platform now extracts claim number, cause of loss and amount paid with the exact quote and page for each figure, checks them automatically and sends doubtful ones to a person. That makes every figure auditable. The trade-off is that some extractions wait for a human, which I think is right for anything that feeds a risk or payment decision.*

New words in this chapter, explained in the glossary:[Threads, processes and the GIL](glossary.md#g-threads)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Feature](glossary.md#g-feature)[Parsing](glossary.md#g-parse)[Hashing](glossary.md#g-hashing)[PII, ACLs, data residency and audit trail](glossary.md#g-pii)[Multimodal model, OCR and vision-language model](glossary.md#g-multimodal)[Chunking](glossary.md#g-chunk)[Vector database and index](glossary.md#g-vectordb)[Reranker and top-k](glossary.md#g-rerank)[Queue](glossary.md#g-queue)[Kafka, change-data-capture and Parquet](glossary.md#g-streaming)[Kubernetes, autoscaling and replicas](glossary.md#g-k8s)[Idempotency](glossary.md#g-idempotency)[Retry, backoff and circuit breaker](glossary.md#g-retry)[Dead-letter queue, outbox, lease and heartbeat](glossary.md#g-deadletter)[Large language model (LLM)](glossary.md#g-llm)[Model routing](glossary.md#g-routing)[Embedding](glossary.md#g-embedding)[CI/CD, tests and regression suites](glossary.md#g-cicd)[Caching](glossary.md#g-cache)[API, service and rate limit](glossary.md#g-api)[Precision and recall](glossary.md#g-precrec)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[GPU and CPU](glossary.md#g-gpu)[Token](glossary.md#g-token)[Fallback](glossary.md#g-fallback)[Batching](glossary.md#g-batching)[p99 (the slowest 1%)](glossary.md#g-p99)[Observability, tracing, SLO and error budget](glossary.md#g-observability)[Little's law and utilisation](glossary.md#g-littleslaw)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Probability score and threshold (cut-off)](glossary.md#g-score)[Label (outcome)](glossary.md#g-label)[Training, validation and test data](glossary.md#g-split)[Ranking metrics: recall@k, NDCG, CTR](glossary.md#g-ndcg)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[Golden set (evaluation set)](glossary.md#g-golden)

Compliance gave us the acceptance test: "Every number the system gives me, I want to click and see the exact place on the exact page it came from." That one sentence shapes the whole design. Provenance isn't a [feature](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") added at the end. It's a field carried from [parse](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.") to answer.

![The glossed manuscript](../art/docintel.svg)

> **The muse: The glossed manuscript.** Medieval scholars didn't print bare claims. The central text sat in the middle of the page, and commentary (the gloss) wrapped around it, every remark tied to the exact line it explained. A reader could always ask "says who, and where?" and get an answer by moving their eyes a few centimetres.
>
> **The bridge.** Document intelligence is a glossed manuscript for machines. Each extracted field and each sentence of an answer is a gloss that must point to its line: document, page, bounding box. Provenance isn't decoration added at the end. It's the layout of the whole page.

#### Ingestion (event-driven, idempotent)

**Upload or sync**[Hash](glossary.md#g-hashing "A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets."), dedupe, version, [ACL](glossary.md#g-pii "Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when.")

**Route + parse**Layout, [OCR](glossary.md#g-multimodal "A multimodal model handles more than one kind of input, such as text and images, together. OCR turns pictures of text into text. A vision-language model can describe and answer questions about images."), tables, figures (Ch. 10)

**Extract**Schema-first fields with evidence

**Validate**Types, rules, quote-on-page

**Human review**Low confidence only

**Store**SQL fields + [chunk](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") [index](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.")

#### Question answering

**Route**Fact lookup, aggregate or open question

**Retrieve**Hybrid + ACL + latest version

**[Rerank](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.")**

**Answer**Numbered sources

**Verify**Citation → page + bounding box

**Audit log**

- **Ingestion at scale.** An object store plus a [queue](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.") (SQS, Service Bus, [Kafka](glossary.md#g-streaming "Data plumbing. Change-data-capture copies every change from a live database as it happens. Kafka is a system for streaming such events between systems. Parquet is an efficient file format for storing large tables for analysis, often in a 'data lake'.")) and stateless parse workers that [autoscale](glossary.md#g-k8s "Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up.") on queue depth. Each step is [idempotent](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.") and keyed by file hash, so [retries](glossary.md#g-retry "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down.") are safe. Failed documents go to a [dead-letter queue](glossary.md#g-deadletter "Patterns for reliable background work. An outbox records an action in the same step as the change it belongs to, so it's never lost. A lease or heartbeat lets other workers take over a job if its worker dies. A dead-letter queue holds jobs that keep failing, for a person to inspect.") with the reason.
- **Extraction.** Schema-first: define the fields (claim ID, peril, amount, dates) as a typed model, and have the [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") or document-AI fill it with an *evidence quote and page* for each field. Validate types and business rules, and check the quote really appears on that page. Failures go to retry-with-errors, then to human review.
- **Two stores, two kinds of question.** Extracted fields go to SQL ("total flood paid in Q3" is a query, not a retrieval). Chunks go to a hybrid index for open questions. A [router](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.") decides which, or calls both.
- **Citations.** Every chunk keeps doc ID, version, page and bounding box. The answer cites \[n\], the UI highlights the box on the page, and uncited sentences are rejected or flagged.
- **Enterprise concerns.** ACLs enforced at retrieval time (never trust the LLM to withhold), PII handling, data residency, encryption, an audit trail of question, sources, answer and model version, and retention policies.
- **Production-ready, for thousands of documents.** Incremental re-indexing, a versioned [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") model, a golden-set evaluation in [CI](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do."), [caching](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") of frequent questions, [rate limiting](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429)."), cost tracking per tenant, dashboards for parse failures, retrieval [recall](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.") and [faithfulness](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading."), and a feedback button wired into the eval set.

### Thousands of concurrent queries

> **💡 In plain words**
>
> How to serve thousands of questions at once, in plain terms.
>
> **Many identical servers** behind a traffic distributor, with more added automatically when queues grow; since each request mostly waits on other systems, they handle many at once. **Copies of the search indexes** for reading, split by client or collection. **Questions turned into numbers in groups** on [GPUs](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models."), with caching for common questions. **A single gateway to the AI provider** that enforces limits per client, retries and switches provider when needed, routes easy questions to cheaper models, streams answers and counts [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens."). **Graceful [fallback](glossary.md#g-fallback "A backup option the system switches to when the main one fails: another model, another provider or a saved answer.")**: when the AI is overloaded, return the ranked documents without a written answer rather than timing out. **Load-test** to the speed target, then keep spare capacity, running at about 70% busy.

- Stateless async API servers behind a load balancer, autoscaled on concurrency and queue depth. Each request is mostly waiting on I/O, so async throughout (Chapter 29).
- Vector and search indexes replicated for reads and sharded by tenant or collection. Embedding of queries [batched](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") on GPU workers, and caches for frequent queries and embeddings.
- An LLM gateway: rate limiting per tenant, retries and fallbacks (Chapter 28), model routing to cut cost (Chapter 26), streaming responses, token accounting.
- Back-pressure and graceful degradation: when the LLM tier saturates, return ranked documents without a generated answer instead of timing out.
- Load-test to the [p99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") [SLO](glossary.md#g-observability "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it."), then add headroom: about 70% [utilisation](glossary.md#g-littleslaw "Little's law: the number of people waiting equals the arrival rate multiplied by how long each waits. Utilisation is how busy a server is. As utilisation approaches 100%, queues grow explosively.") (Chapter 26).

### The code: extraction that must prove itself

```python
# Document intelligence: schema-first extraction where every field carries its evidence
import json
from pydantic import BaseModel, Field, ValidationError, field_validator

class Evidence(BaseModel):
    page: int = Field(ge=1)
    quote: str = Field(min_length=3)          # verbatim span from the page

class ClaimFields(BaseModel):
    claim_id: str = Field(pattern=r"^CLM-\d{5}$")
    peril: str
    paid_gbp: float = Field(ge=0)
    evidence: dict[str, Evidence]             # one Evidence per extracted field

    @field_validator("peril")
    @classmethod
    def known_peril(cls, v):
        if v not in {"Flood", "Fire", "Theft", "Storm"}:
            raise ValueError(f"unknown peril {v!r}")
        return v

def validate(llm_json: str, pages: dict[int, str]):
    """Parse, type-check, then prove each quote exists on the cited page."""
    try:
        rec = ClaimFields.model_validate_json(llm_json)
    except ValidationError as e:
        return None, [err["msg"] for err in e.errors()]           # -> retry with the errors
    missing = [f for f, ev in rec.evidence.items() if ev.quote not in pages.get(ev.page, "")]
    return (rec, []) if not missing else (None, [f"unsupported: {m}" for m in missing])

pages = {1: "| CLM-00007 | Fire | 2026-08-17 | 56,433 |"}
good = {"claim_id": "CLM-00007", "peril": "Fire", "paid_gbp": 56433,
        "evidence": {"paid_gbp": {"page": 1, "quote": "56,433"}, "peril": {"page": 1, "quote": "Fire"}}}
bad = {**good, "paid_gbp": 65433, "evidence": {"paid_gbp": {"page": 1, "quote": "65,433"}}}
print(validate(json.dumps(good), pages)[0])
print(validate(json.dumps(bad), pages)[1])            # hallucinated number caught -> human queue
print(validate(json.dumps({**good, "peril": "Asteroid"}), pages)[1])
```

📄 [`code/19-docintel/c21_docintel.py`](../code/19-docintel/c21_docintel.py). Output when run:

    claim_id='CLM-00007' peril='Fire' paid_gbp=56433.0 evidence={'paid_gbp': Evidence(page=1, quote='56,433'), 'peril': Evidence(page=1, quote='Fire')}
    ['unsupported: paid_gbp']
    ["Value error, unknown peril 'Asteroid'"]

### ⚖️ The trade-off card

**Why this**

Extracting each fact with its quote turns "the model said so" into "page 4 says so". Keeping structured facts in a database and documents in search answers both lookup and total questions properly.

**Where it breaks**

- Totals calculated across pages have no single quote, so reference the table instead.
- Evidence that's reworded fails exact-match checks, so allow close matches.
- The queue of items waiting for human review grows faster than people can clear it.

**How you'd know it's getting worse**

- [Accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") of extracted facts on a checked sample.
- How often checks fail, by document type.
- The size and age of the human-review queue.
- Whether users find the highlighted evidence really supports the answer.

#### ⚙️ The technical version, for the interview

**Why this**

Typed extraction plus evidence turns "the model said so" into "page 4 says so". Splitting SQL from retrieval answers both lookup and aggregate questions properly.

**Where it breaks**

- Values computed across pages, like totals, have no single quote: cite the table instead.
- Paraphrased evidence fails exact-match checks: use fuzzy matching with a [threshold](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it.").
- The human-review queue grows faster than reviewers can clear it.

**How you'd know it's getting worse**

- Field-level accuracy on a [labelled](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") sample.
- [Validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") failure rate per template.
- Review-queue size and age.
- Citation [click-through](glossary.md#g-ndcg "Ways to measure a ranked list. Recall@k: is the right item somewhere in the top k? NDCG: are the best items near the top, with more credit for higher places? CTR (click-through rate): how often people click what's shown.") ("did the highlight support it?").
- Dead-letter volume.

### 🎤 Say it in the room

> "I design around provenance. Ingestion is event-driven: files land in object storage, a queue fans out to autoscaling parse workers that are idempotent by file hash, and failures go to a dead-letter queue. Parsing routes documents to layout parsers, OCR or vision models, and emits typed blocks with page and bounding box. Extraction is schema-first: an LLM fills a [Pydantic](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.") model with an evidence quote and page per field. I validate types and business rules, check that the quote is really on that page, and send low-confidence cases to human review. Fields go to SQL for aggregate questions, chunks go to a hybrid index for open ones, and a router picks. Answers cite numbered sources mapped to page highlights. Permissions are enforced in retrieval, everything is audit-logged, and a [golden set](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.") runs in CI so quality is measured, not hoped for."

### Follow-ups they'll ask

How do you handle document versions?  
Version metadata on every chunk, a "latest effective version" filter by default, and an explicit "as at date" query for history.

How do you measure extraction quality?  
A labelled sample per template, with field-level precision and recall and exact or tolerance match for numbers. Track it per document type, because averages hide broken templates.

---
[← Chapter 18](18-search.md) · [Contents](../README.md#chapters) · [Chapter 20 →](20-guardrails.md)
