[← Chapter 16](16-embeddings.md) · [Contents](../README.md#chapters) · [Chapter 18 →](18-search.md)

# Chapter 17 · Top-K: the dial between missing it and drowning in it

*Asked in: PwC · Stage 1 · Q3 · Apple · R2 · Q3*

> How do you choose [Top-K](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") in retrieval, and what gets worse when that number is too high or too low?

> How does [cross-encoder](glossary.md#g-crossenc "Two ways to compare a question with a document. A bi-encoder (two towers) turns each into numbers separately and compares the numbers, which is fast enough for millions of documents. A cross-encoder reads the question and document together, which is far more accurate but too slow for more than a shortlist.") reranking improve retrieval quality, and what are its [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") trade-offs?

> **📁 The case file · Chapter 17** · claims stage: **Read**
>
> **The business problem:** With too few passages, answers miss conditions; with too many, costs double and the assistant quotes outdated wordings.
>
> **What this chapter builds:** A measured way to choose how many passages to give the AI for each answer, plus a second, more careful ranking step that puts the most relevant passages first.
>
> **Goes in → comes out:** Search results → the right handful of passages for each answer
>
> **Why it matters to Bernoulli Re:** Balances answer quality against cost and speed, based on measurement rather than guesswork.
>
> **Next:** Chapter 18: finding similar past claims.
>
> **My update for the tech lead, in plain language:** *I measured how many document passages each answer needs, instead of guessing. Too few misses conditions; too many raises costs and confuses the model. I've set it where the measured quality stops improving, and added a second ranking step so the best passages come first.*

New words in this chapter, explained in the glossary:[Reranker and top-k](glossary.md#g-rerank)[Cross-encoder and bi-encoder (two towers)](glossary.md#g-crossenc)[Latency](glossary.md#g-latency)[Token](glossary.md#g-token)[Large language model (LLM)](glossary.md#g-llm)[Precision and recall](glossary.md#g-precrec)[Chunking](glossary.md#g-chunk)[Hallucination](glossary.md#g-hallucination)[Probability score and threshold (cut-off)](glossary.md#g-score)[GPU and CPU](glossary.md#g-gpu)[Embedding](glossary.md#g-embedding)[Cosine similarity and dot product](glossary.md#g-cosine)[Transformer and attention](glossary.md#g-transformer)[Batching](glossary.md#g-batching)[Quantisation and distillation](glossary.md#g-quantisation)[Caching](glossary.md#g-cache)[Fairness and proxy features](glossary.md#g-fairness)[Golden set (evaluation set)](glossary.md#g-golden)[Prompt and prompt engineering](glossary.md#g-prompt)

Someone set k = 3 "to save [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.")". Answers that needed the definition *and* the exclusion clause got half the story. Someone else set k = 40 "to be safe". Costs tripled, latency doubled, and the [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") started quoting the wrong year's wording. Neither number was chosen. Both were guessed.

![Goldilocks and the three bowls](../art/topk.svg)

> **The muse: Goldilocks and the three bowls.** Goldilocks tried three bowls of porridge: too hot, too cold, just right. Top-K is the same fairy tale with tokens. Too few chunks and the answer is missing a spoonful of evidence. Too many and it's scalding with distractors, conflicting versions and cost.
>
> **The bridge.** The story leaves out one thing: Goldilocks *tasted* each bowl. Your golden set is the tasting. Plot recall@k, find where the curve flattens, and stop there, with a reranker making sure the spoonfuls you keep are the good ones.

### The maths

> **💡 In plain words**
>
> Two measures. **[Recall@k](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.")**: across your test questions, how often the right passage is somewhere in the top k results. **Precision@k**: of the top k, the share that are actually relevant.
>
> As k grows, recall rises then flattens, precision falls, and cost rises in step. **Too few** passages and the evidence is missing, so you get "not found", half-answers, or made-up filler. **Too many** and the AI is distracted by irrelevant or outdated passages, costs and delays rise, and models tend to overlook information buried in the middle of a long input.
>
> The fix is two dials. Retrieve generously (30–50) so the right passage is almost certainly in the pile, then let a careful re-ranker keep only the best 3–8 for the AI. Better still, keep passages above a relevance score, so easy questions use fewer.

    recall@k = (1/|Q|) Σ_q 1[rank of gold chunk ≤ k]   ·   precision@k = relevant in top k / k

*Recall rises with k and then plateaus. Precision falls roughly as 1/k. Tokens and cost grow linearly.*

- **Too low:** missing evidence leads to "not found" answers, partial answers, and [hallucination](glossary.md#g-hallucination "When an AI model states something false with confidence, often a plausible-sounding detail it made up.") to fill the gap. Multi-part questions suffer most.
- **Too high:** distractors and conflicting versions in the context, higher cost and latency, context-window pressure, and the "lost in the middle" effect (Liu et al., 2023): models use information at the start and end of a long context better than in the middle.
- **The fix is two dials, not one:** a high *retrieval* k (30–50) for recall, then a reranker and a small *context* k (3–8) for precision. Better still, a relevance-score [cut-off](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it."), so easy questions get fewer chunks.

> 🎛️ **Interactive figure:** Choose k: recall against tokens and distractors. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#topk).

### Cross-encoder reranking: precision at a price

> **💡 In plain words**
>
> Two ways to judge relevance.
>
> A **bi-encoder**, used for the first search, turns the question and each passage into numbers separately; the passages' numbers are computed in advance, so comparing is a single quick calculation per passage. Fast, but the question and passage never actually "read" each other.
>
> A **cross-encoder** reads the question and passage together, so every word of one can look at every word of the other. Much better judgement, but it must run a full model once for every question–passage pair, at question time.
>
> So it's used only on a shortlist. Fifty pairs take tens of milliseconds on a [GPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models."), seconds on an ordinary processor. Ways to cut the cost: rerank fewer, process pairs together, use a smaller reranker, reuse results for common questions, or use a middle-ground design (ColBERT) that does most of the work in advance.

- **Bi-encoder** (retrieval): query and document are [embedded](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") *separately*, so document vectors are precomputed and search is one [dot product](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated.") per candidate. Fast, but the two never "read" each other.
- **Cross-encoder** (reranking): query and document go through the [Transformer](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") *together*, so every query token attends to every document token. Much more precise relevance, but one full forward pass per (query, document) pair, computed at query time.
- **Latency:** roughly k × the per-pair cost. Fifty pairs of 300 tokens on a GPU is tens of milliseconds [batched](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently."), and seconds on a CPU one at a time. Mitigate by reranking only the top 20–50, batching pairs on a GPU, using a small or [distilled](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.") reranker, [caching](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") frequent queries, or a middle ground like ColBERT's late interaction (precomputed token vectors, cheap token-level matching).

### The code: choose k from your golden set

```python
# Choosing Top-K from data: recall@k on a golden set, priced in tokens
import numpy as np
rng = np.random.default_rng(16)

# Rank of the correct chunk for 500 labelled questions (from your eval harness).
# Here: most land early, a long tail land late, some never retrieved (rank = inf).
ranks = np.where(rng.random(500) < 0.92, rng.geometric(0.35, 500), np.inf)

tokens_per_chunk, budget = 350, 6_000
print("  k   recall@k   context tokens   precision proxy (1/k)")
for k in [1, 3, 5, 8, 10, 15, 20, 30]:
    print(f"{k:3d}   {np.mean(ranks <= k):7.1%}   {k * tokens_per_chunk:14,}   {1 / k:8.2f}")

# Rule: smallest k reaching 95% of the best achievable recall, within the token budget
best = np.mean(ranks <= 30)
k_star = next(k for k in range(1, 31) if np.mean(ranks <= k) >= 0.95 * best)
print(f"k* = {k_star}  ({k_star * tokens_per_chunk:,} tokens, budget {budget:,})")
# Common pattern: retrieve 30-50 cheaply, rerank, pass k* to the LLM.
```

📄 [`code/17-topk/c16_topk.py`](../code/17-topk/c16_topk.py). Output when run:

      k   recall@k   context tokens   precision proxy (1/k)
      1     32.6%              350       1.00
      3     63.6%            1,050       0.33
      5     78.8%            1,750       0.20
      8     89.0%            2,800       0.12
     10     89.6%            3,500       0.10
     15     91.0%            5,250       0.07
     20     91.0%            7,000       0.05
     30     91.0%           10,500       0.03
    k* = 8  (2,800 tokens, budget 6,000)

### ⚖️ The trade-off card

**Why this**

Choose the number of passages from measurement: the smallest number that finds almost everything findable, within the cost budget, after a second ranking step has put the best ones first.

**Where it breaks**

- One fixed number for every kind of question: a simple lookup needs two passages, a comparison may need ten.
- A number chosen before a large batch of new documents arrived.

**How you'd know it's getting worse**

- The trend in how often the right passage is found.
- The passage actually quoted slipping further down the list.
- Cost per answer.
- More 'not found' or contradictory answers.

#### ⚙️ The technical version, for the interview

**Why this**

k is chosen from data: the smallest k that reaches about 95% of achievable recall within the token budget, after a reranker has made the top of the list trustworthy.

**Where it breaks**

- One fixed k for every query type. Lookups need 2, comparisons need 10, so adapt by query class or score threshold.
- k tuned before new documents arrived (Chapter 21).

**How you'd know it's getting worse**

- Recall@k trend on the [golden set](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.").
- Average rank of the cited chunk creeping up.
- Token cost per answer.
- Rising "Not found" or conflicting-answer rates.

### 🎤 Say it in the room

> "I separate two k's. Retrieval k is high, 30 to 50, because recall is cheap there. Context k, after a cross-encoder rerank, is small, typically 3 to 8, because that's what the LLM pays for. I pick it with a golden set: plot recall@k and take the smallest k that gets about 95% of the plateau within the token budget. Too low and you miss evidence, especially for multi-part questions, so you get not-found or hallucinated filler. Too high and you add distractors and conflicting versions, cost and latency, and the lost-in-the-middle effect. Even better than a fixed k is a rerank score threshold, so k adapts to the question."

### Follow-ups they'll ask

What's MMR?  
Maximal Marginal Relevance picks chunks that are relevant *and* different from those already chosen. It's a good cure when near-duplicates hog the top k.

Where do you put the best chunk in the [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.")?  
At the start (or the end). Avoid burying it mid-context.

---
[← Chapter 16](16-embeddings.md) · [Contents](../README.md#chapters) · [Chapter 18 →](18-search.md)
