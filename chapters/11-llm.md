[← Chapter 10](10-bert.md) · [Contents](../README.md#chapters) · [Chapter 12 →](12-rag.md)

# Chapter 11 · Inside a modern LLM: tokens, caches, experts and the temperature dial

*Asked in: internals*

> From the AIMLInterviews 2026 question list: What is the KV [cache](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") and how does its memory scale? MHA vs MQA vs GQA? What is RoPE? Explain [temperature](glossary.md#g-temperature "A setting that controls how adventurous a language model's word choices are. Low gives consistent, predictable answers; high gives varied, creative ones."), [top-k](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") and top-p. How does speculative decoding work? What is a Mixture-of-Experts model, and what's the difference between active and total parameters?

> **📁 The case file · Chapter 11** · claims stage: **Read**
>
> **The business problem:** Finance asks why AI answers cost more at busy times and why the same question can get differently worded answers.
>
> **What this chapter builds:** An explanation of how AI language models produce text one word-piece at a time, what drives cost and speed, and the settings that make answers more consistent.
>
> **Goes in → comes out:** A question → an answer with predictable cost and consistency
>
> **Why it matters to Bernoulli Re:** Makes the AI budget forecastable and answers consistent where consistency matters.
>
> **Next:** Chapter 12: answering from the company's own documents.
>
> **My update for the tech lead, in plain language:** *I've worked out what drives the AI bill and the [response times](glossary.md#g-latency "How long one request takes, from asking to getting the answer."): mostly the amount of text we send and receive, and how many people use it at once. I've set it so the same question gets the same wording where consistency matters. We can now forecast costs per user, which I'd like to agree a budget against.*

New words in this chapter, explained in the glossary:[Large language model (LLM)](glossary.md#g-llm)[Caching](glossary.md#g-cache)[Temperature](glossary.md#g-temperature)[Reranker and top-k](glossary.md#g-rerank)[Latency](glossary.md#g-latency)[Token](glossary.md#g-token)[Context window](glossary.md#g-context)[Transformer and attention](glossary.md#g-transformer)[Batching](glossary.md#g-batching)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Classification and regression](glossary.md#g-classreg)[Model routing](glossary.md#g-routing)[Prompt and prompt engineering](glossary.md#g-prompt)[Quantisation and distillation](glossary.md#g-quantisation)[Precision and recall](glossary.md#g-precrec)

Bernoulli's CFO looked at the inference bill and asked why answers cost more at 4 p.m. than at 4 a.m., and why the same question sometimes got different wording. Answering means opening the box: how text becomes [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens."), how each new token is chosen, and where the memory goes.

![The oracle's temperature](../art/llm.svg)

> **The muse: The oracle's temperature.** At Delphi, the Pythia sat on a tripod above a chasm and gave Apollo's answers, famous for their ambiguity. When King Croesus asked whether to attack Persia, he was told a great empire would fall. It did: his own. Over a thousand years, the oracle survived by tuning, in effect, how literal or how loose an answer could be.
>
> **The bridge.** Temperature is that dial. Near zero, the model always picks its top word: repeatable, safe, sometimes dull. Raise it and lower-probability words get a chance: creative, and closer to riddles. Top-k and top-p fence off the absurd. And the KV cache is the oracle's memory of everything said so far in the session.

### From text to tokens to text

- **Tokenisation:** byte-pair encoding (BPE) repeatedly merges the most frequent adjacent symbol pairs into a vocabulary (often 30k–200k tokens). Rare words split into pieces, and cost and [context](glossary.md#g-context "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.") limits are counted in these pieces.
- **Positions:** RoPE rotates query and key vectors by an angle proportional to position, so [attention](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") scores depend on *relative* distance. It's the default in modern LLMs, and context can be stretched with interpolation tricks (for example YaRN).
- **Block internals:** pre-norm with RMSNorm, SwiGLU feed-forward layers, causal masking (each token sees only the past).
- **Attention variants:** multi-head (MHA) has separate K and V per head. Multi-query (MQA) shares one K and V across all heads. Grouped-query (GQA) shares K and V within groups, giving most of MHA's quality with a fraction of its KV cache, which is why Llama-family models adopted it.

&nbsp;

    KV cache = 2 × layers × KV heads × head dim × sequence × batch × bytes

*For a 32-layer model at 8k tokens and batch 16 in fp16: about 69 GB with 32 KV heads, about 17 GB with GQA's 8. That memory, not compute, often caps [concurrency](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.").*

### Choosing the next token

    p_i = exp(z_i / T) / Σ_j exp(z_j / T)

*Temperature T \< 1 sharpens towards the top token. T \> 1 flattens. Top-k keeps the k best. Top-p (nucleus) keeps the smallest set whose probability reaches p. Greedy (T → 0) is deterministic, and beam search keeps several candidate sequences.*

That's why the same question can be worded differently: sampling at T \> 0. For extraction and [classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") use T near 0 and constrained decoding (a JSON schema). For drafting, use moderate T with top-p.

### Making it cheaper and faster

- **Mixture of Experts:** each layer has many feed-forward experts, and a [router](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.") sends each token to a few. Total parameters are large, but *active* parameters per token (what you pay in compute) are much smaller. All experts still have to fit in memory.
- **Speculative decoding:** a small draft model proposes several tokens, and the big model verifies them in one parallel pass, accepting the agreeing prefix. Same output distribution, fewer slow steps.
- **Serving:** prefill (reading the [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples."), compute-bound) versus decode (one token at a time, memory-bound); continuous batching and paged KV memory (vLLM); prefix caching; [quantisation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.") (INT8/INT4 via GPTQ or AWQ, FP8, KV-cache quantisation); tensor and pipeline parallelism (Chapter 26).
- **Scaling laws:** Chinchilla (2022) found compute-optimal training uses roughly 20 tokens per parameter, so many models were under-trained for their size.

### The code

```python
# Inside a modern LLM: decoding knobs, causal mask, KV-cache memory (MHA vs GQA), MoE parameters
import numpy as np
rng = np.random.default_rng(32)

def sample(logits, temperature=1.0, top_k=None, top_p=None):
    z = logits / max(temperature, 1e-6)                     # T < 1 sharpens, T > 1 flattens
    if top_k:
        z = np.where(z >= np.sort(z)[-top_k], z, -np.inf)   # keep the k best tokens
    p = np.exp(z - z.max()); p /= p.sum()
    if top_p:                                               # nucleus: smallest set with mass >= top_p
        order = np.argsort(-p); keep = order[: np.searchsorted(np.cumsum(p[order]), top_p) + 1]
        q = np.zeros_like(p); q[keep] = p[keep]; p = q / q.sum()
    return p

logits = np.array([4.0, 3.5, 2.0, 1.0, 0.5, -1.0])          # "excluded", "covered", ...
for kw in [dict(temperature=0.2), dict(temperature=1.0), dict(temperature=1.5),
           dict(temperature=1.0, top_k=2), dict(temperature=1.0, top_p=0.9)]:
    print(f"{str(kw):<34} {np.round(sample(logits, **kw), 3)}")

causal = np.triu(np.full((4, 4), -np.inf), k=1)             # added to scores: no peeking ahead
print("causal mask row 1:", causal[1])

def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_=2):
    return 2 * layers * kv_heads * head_dim * seq * batch * bytes_ / 1e9   # 2 = keys + values

cfg = dict(layers=32, head_dim=128, seq=8_192, batch=16)    # a 7-8B class model, fp16
print(f"KV cache  MHA (32 KV heads): {kv_cache_gb(kv_heads=32, **cfg):.1f} GB   "
      f"GQA (8 KV heads): {kv_cache_gb(kv_heads=8, **cfg):.1f} GB")

experts, active, expert_params, shared = 8, 2, 5.6e9, 1.6e9           # a Mixtral-like layout
print(f"MoE: total {(shared + experts * expert_params) / 1e9:.0f}B params, "
      f"active per token {(shared + active * expert_params) / 1e9:.0f}B")
```

📄 [`code/11-llm/c32_llm_internals.py`](../code/11-llm/c32_llm_internals.py). Output when run:

    {'temperature': 0.2}               [0.924 0.076 0.    0.    0.    0.   ]
    {'temperature': 1.0}               [0.547 0.332 0.074 0.027 0.017 0.004]
    {'temperature': 1.5}               [0.445 0.319 0.117 0.06  0.043 0.016]
    {'temperature': 1.0, 'top_k': 2}   [0.622 0.378 0.    0.    0.    0.   ]
    {'temperature': 1.0, 'top_p': 0.9} [0.574 0.348 0.078 0.    0.    0.   ]
    causal mask row 1: [  0.   0. -inf -inf]
    KV cache  MHA (32 KV heads): 68.7 GB   GQA (8 KV heads): 17.2 GB
    MoE: total 46B params, active per token 13B

### ⚖️ The trade-off card

**Why this**

Knowing where the memory and time go tells us which cost lever to pull: some settings let more users share the hardware, others make answers faster.

**Where it breaks**

- Making answers consistent doesn't make them correct.
- Some cost-saving settings slightly reduce quality.
- Stretching a model to read longer text weakens its memory of the start.

**How you'd know it's getting worse**

- How long the first word takes to appear, and how fast the rest follows.
- How much memory each conversation uses.
- Quality on long-document tests as the amount of text grows.

#### ⚙️ The technical version, for the interview

**Why this**

Knowing where memory and latency go (KV cache, decode steps) tells you which lever matters: GQA and KV quantisation for concurrency, speculative decoding for latency, MoE for quality per unit of compute.

**Where it breaks**

- Low temperature doesn't make a model correct, only consistent.
- MQA can cost quality.
- MoE needs all experts in memory and balanced routing.
- Speculative decoding gains little when the draft disagrees often.
- Context-stretching degrades long-range [recall](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.").

**How you'd know it's getting worse**

- Time-to-first-token (prefill) against tokens per second (decode).
- KV-cache memory utilisation and evictions.
- Draft acceptance rate.
- Quality on long-context evals as context grows.

### 🎤 Say it in the room

> "Text becomes BPE tokens. Each decoder block applies causal self-attention with rotary position encoding, then a SwiGLU feed-forward, with RMSNorm pre-normalisation. Generation stores past keys and values in a KV cache, whose memory is two times layers times KV heads times head dimension times sequence times batch times bytes, which is why GQA, sharing K and V across head groups, matters so much for serving. The next token comes from a softmax over logits divided by temperature, optionally truncated with top-k or top-p. MoE routes each token to a few experts, so active parameters are a fraction of the total. Speculative decoding lets a small model draft and the big one verify in parallel. Each choice trades quality, memory and latency."

### Follow-ups they'll ask

Why does the KV cache make the second token faster than the first?  
The first token needs a full prefill over the prompt. After that, each step computes attention only for the new token against cached keys and values.

What is FlashAttention?  
An exact attention algorithm that tiles the computation to stay in fast on-chip memory, avoiding the n × n matrix in GPU main memory. Same result, much less memory traffic.

---
[← Chapter 10](10-bert.md) · [Contents](../README.md#chapters) · [Chapter 12 →](12-rag.md)
