[← Chapter 10](10-bert.md) · [Contents](../README.md#chapters) · [Chapter 12 →](12-rag.md)

# Chapter 11 · Inside a modern LLM: tokens, caches, experts and the temperature dial

*Asked in: internals*

> From the AIMLInterviews 2026 question list: What is the [KV cache](glossary.md#g-kvcache "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation.") and how does its memory scale? MHA vs [MQA](glossary.md#g-gqa "Ways to shrink the KV cache. Normally each attention 'head' keeps its own notes; multi-query attention (MQA) makes all heads share one set, and grouped-query attention (GQA) makes small groups share.") vs GQA? What is [RoPE](glossary.md#g-positional "Attention on its own doesn't know word order, so models add information about each token's position. RoPE and ALiBi are two popular ways to do it, and they affect how well a model copes with longer text than it was trained on.")? Explain [temperature](glossary.md#g-temperature "A setting that controls how adventurous a language model's word choices are. Low gives consistent, predictable answers; high gives varied, creative ones."), [top-k](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") and [top-p](glossary.md#g-sampling "Ways a model chooses each next token from its list of probabilities. Greedy: always the most likely. Top-k / top-p: pick randomly among only the most likely few. Beam search: keep several candidate sentences going and pick the best at the end."). How does [speculative decoding](glossary.md#g-speculative "A speed-up where a small, fast model guesses the next several tokens and the big model checks them all at once, keeping the ones it agrees with.") work? What is a Mixture-of-Experts model, and what's the difference between active and total [parameters](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.")?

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

New words in this chapter, explained in the glossary:[Large language model (LLM)](glossary.md#g-llm)[KV cache](glossary.md#g-kvcache)[GQA and MQA (sharing the attention memory)](glossary.md#g-gqa)[Positional encoding (RoPE, ALiBi)](glossary.md#g-positional)[Temperature](glossary.md#g-temperature)[Reranker and top-k](glossary.md#g-rerank)[Sampling, top-k, top-p and beam search](glossary.md#g-sampling)[Speculative decoding](glossary.md#g-speculative)[Attention heads, layers and parameters](glossary.md#g-multihead)[Latency](glossary.md#g-latency)[Gaussian, Poisson and Bernoulli distributions](glossary.md#g-distributions)[Token](glossary.md#g-token)[Transformer and attention](glossary.md#g-transformer)[Caching](glossary.md#g-cache)[Tokenizer and BPE](glossary.md#g-bpe)[Context window](glossary.md#g-context)[Query rewriting, multi-query and HyDE](glossary.md#g-hyde)[Batching](glossary.md#g-batching)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Classification and regression](glossary.md#g-classreg)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[Mixture of experts (MoE)](glossary.md#g-moe)[Prompt and prompt engineering](glossary.md#g-prompt)[Quantisation and distillation](glossary.md#g-quantisation)[Model routing](glossary.md#g-routing)[Prefill and decode](glossary.md#g-prefill)[Precision and recall](glossary.md#g-precrec)[Little's law and utilisation](glossary.md#g-littleslaw)[Encoder and decoder models](glossary.md#g-encdec)[Softmax, sigmoid and logits](glossary.md#g-softmax)[GPU and CPU](glossary.md#g-gpu)

[Bernoulli](glossary.md#g-distributions "Standard shapes for randomness. Gaussian (normal): the bell curve, for measurements. Poisson: for counts of events. Bernoulli: for yes/no outcomes.")'s CFO looked at the inference bill and asked why answers cost more at 4 p.m. than at 4 a.m., and why the same question sometimes got different wording. Answering means opening the box: how text becomes [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens."), how each new token is chosen, and where the memory goes.

![The oracle's temperature](../art/llm.svg)

> **The muse: The oracle's temperature.** At Delphi, the Pythia sat on a tripod above a chasm and gave Apollo's answers, famous for their ambiguity. When King Croesus asked whether to attack Persia, he was told a great empire would fall. It did: his own. Over a thousand years, the oracle survived by tuning, in effect, how literal or how loose an answer could be.
>
> **The bridge.** Temperature is that dial. Near zero, the model always picks its top word: repeatable, safe, sometimes dull. Raise it and lower-probability words get a chance: creative, and closer to riddles. Top-k and top-p fence off the absurd. And the KV cache is the oracle's memory of everything said so far in the session.

### From text to tokens to text

> **💡 In plain words**
>
> What happens inside a language model, step by step.
>
> **Tokens:** text is split into pieces using a vocabulary built by repeatedly merging the most common letter pairs; common words become one piece, rare ones several. **Position:** each piece is tagged with where it sits, using a rotation trick (RoPE) that makes the model sensitive to how far apart words are. **Inside each layer:** standard components keep the numbers stable, and each token can only look at tokens before it. **Sharing [attention](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") memory:** MQA and GQA let groups of attention heads share their notes, cutting memory with little loss in quality.
>
> The formula estimates that memory (the KV [cache](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.")): two stores × layers × heads × head size × text length × number of users × bytes. The worked example: about 69 GB without sharing, 17 GB with GQA. That memory, not raw computing power, usually limits how many users one machine can serve.

- **Tokenisation:** [byte-pair](glossary.md#g-bpe "A tokenizer splits text into tokens. Byte-pair encoding (BPE) is the usual method: it starts from single characters and repeatedly merges the most frequent pairs, so common words become one token and rare words are split into pieces.") encoding (BPE) repeatedly merges the most frequent adjacent symbol pairs into a vocabulary (often 30k–200k tokens). Rare words split into pieces, and cost and [context](glossary.md#g-context "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.") limits are counted in these pieces.
- **Positions:** RoPE rotates query and key vectors by an angle proportional to position, so attention scores depend on *relative* distance. It's the default in modern LLMs, and context can be stretched with interpolation tricks (for example YaRN).
- **Block internals:** pre-norm with RMSNorm, SwiGLU feed-forward layers, causal masking (each token sees only the past).
- **Attention variants:** multi-head (MHA) has separate K and V per head. [Multi-query](glossary.md#g-hyde "Techniques that improve a question before searching: rewriting a follow-up into a full question, searching with several phrasings, or (HyDE) having the AI draft a hypothetical answer and searching for passages similar to that.") (MQA) shares one K and V across all heads. Grouped-query (GQA) shares K and V within groups, giving most of MHA's quality with a fraction of its KV cache, which is why Llama-family models adopted it.

&nbsp;

    KV cache = 2 × layers × KV heads × head dim × sequence × batch × bytes

*For a 32-layer model at 8k tokens and batch 16 in fp16: about 69 GB with 32 KV heads, about 17 GB with GQA's 8. That memory, not compute, often caps [concurrency](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.").*

### Choosing the next token

> **💡 In plain words**
>
> At each step the model gives every possible next token a score. The formula turns scores into probabilities, with a **temperature** T that changes how decisive it is. Low T: the top choice dominates, so answers are consistent. High T: probabilities flatten, so answers vary.
>
> Other ways to choose: **top-k** picks only among the k most likely tokens; **top-p** picks among the smallest group that together cover, say, 90% of the probability; **greedy** always takes the top one; **beam search** keeps several candidate sentences going and picks the best.
>
> This is why the same question can come back worded differently: there's deliberate randomness. For extracting facts and filling in forms, use a temperature near zero and a fixed output format. For drafting, allow a little randomness.

    p_i = exp(z_i / T) / Σ_j exp(z_j / T)

*Temperature T \< 1 sharpens towards the top token. T \> 1 flattens. Top-k keeps the k best. Top-p (nucleus) keeps the smallest set whose probability reaches p. Greedy (T → 0) is deterministic, and beam search keeps several candidate sequences.*

That's why the same question can be worded differently: sampling at T \> 0. For extraction and [classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") use T near 0 and constrained decoding (a [JSON](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.") schema). For drafting, use moderate T with top-p.

### Making it cheaper and faster

> **💡 In plain words**
>
> Four ways to cut cost and time.
>
> **[Mixture of experts](glossary.md#g-moe "A model made of many specialist sub-models ('experts'), where a router sends each token to only a few of them. The model is huge in total but each token only uses a small part, so it's cheaper to run than its size suggests."):** the model has many specialist sub-networks, and each token is sent to only a few, so the model knows a lot but each token costs little to process (though all the experts must still fit in memory). **Speculative decoding:** a small, fast model guesses several tokens ahead and the big model checks them in one go, keeping those it agrees with; same answer, fewer slow steps. **Serving tricks:** reading the question is fast and parallel, writing the answer is slow and step by step; tools group users together, reuse common [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") beginnings, and store numbers in compact formats ([quantisation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.")). **Scaling laws:** research found the best use of a fixed training budget is about 20 training tokens per parameter, so many earlier models were too big for the data they were trained on.

- **Mixture of Experts:** each layer has many feed-forward experts, and a [router](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.") sends each token to a few. Total parameters are large, but *active* parameters per token (what you pay in compute) are much smaller. All experts still have to fit in memory.
- **Speculative decoding:** a small draft model proposes several tokens, and the big model verifies them in one parallel pass, accepting the agreeing prefix. Same output distribution, fewer slow steps.
- **Serving:** [prefill](glossary.md#g-prefill "The two phases of a language model's work. Prefill reads the whole input at once (fast per token, done in parallel). Decode writes the answer one token at a time (slower). Time-to-first-token mostly measures prefill.") (reading the prompt, compute-bound) versus decode (one token at a time, memory-bound); continuous batching and paged KV memory (vLLM); prefix caching; quantisation (INT8/INT4 via GPTQ or AWQ, FP8, KV-cache quantisation); tensor and pipeline parallelism (Chapter 26).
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
- KV-cache memory [utilisation](glossary.md#g-littleslaw "Little's law: the number of people waiting equals the arrival rate multiplied by how long each waits. Utilisation is how busy a server is. As utilisation approaches 100%, queues grow explosively.") and evictions.
- Draft acceptance rate.
- Quality on long-context evals as context grows.

### 🎤 Say it in the room

> "Text becomes BPE tokens. Each [decoder](glossary.md#g-encdec "Encoder models (like BERT) read text and produce an understanding of it. Decoder models (like GPT) generate text. Encoder-decoder models do both, for tasks like translation.") block applies causal self-attention with rotary position encoding, then a SwiGLU feed-forward, with RMSNorm pre-normalisation. Generation stores past keys and values in a KV cache, whose memory is two times layers times KV heads times head dimension times sequence times batch times bytes, which is why GQA, sharing K and V across head groups, matters so much for serving. The next token comes from a [softmax](glossary.md#g-softmax "A model's raw output scores are called logits. A sigmoid squashes a single score into a probability between 0 and 1. Softmax turns a list of scores into probabilities that add up to 1.") over logits divided by temperature, optionally truncated with top-k or top-p. MoE routes each token to a few experts, so active parameters are a fraction of the total. Speculative decoding lets a small model draft and the big one verify in parallel. Each choice trades quality, memory and latency."

### Follow-ups they'll ask

Why does the KV cache make the second token faster than the first?  
The first token needs a full prefill over the prompt. After that, each step computes attention only for the new token against cached keys and values.

What is FlashAttention?  
An exact attention algorithm that tiles the computation to stay in fast on-chip memory, avoiding the n × n matrix in [GPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models.") main memory. Same result, much less memory traffic.

---
[← Chapter 10](10-bert.md) · [Contents](../README.md#chapters) · [Chapter 12 →](12-rag.md)
