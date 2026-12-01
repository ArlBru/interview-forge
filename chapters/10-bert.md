[← Chapter 9](09-transformers.md) · [Contents](../README.md#chapters) · [Chapter 11 →](11-llm.md)

# Chapter 10 · BERT, GPT and the three ways to teach a model something

*Asked in: Wipro · Round 1 · Q4 · Wipro · Round 1 · Q5 · Accenture GenAI · R1 · Q4 · Accenture AI/ML · R1 · Q2 · Core-18 · Q13*

> How does [BERT](glossary.md#g-bert "BERT-style models read a whole text in both directions and are good at understanding and sorting it. GPT-style models write text one piece at a time and are good at generating answers.") work, and what are its limitations vs [decoder-only](glossary.md#g-encdec "Encoder models (like BERT) read text and produce an understanding of it. Decoder models (like GPT) generate text. Encoder-decoder models do both, for tasks like translation.") [LLMs](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.")?

> [Fine-tuning](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") vs [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") engineering vs [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references."): when to use each?

> What are the different prompting techniques?

> **📁 The case file · Chapter 10** · claims stage: **Read**
>
> **The business problem:** The team disagrees on whether to train a small specialised model, instruct a general AI chatbot, or [retrain](glossary.md#g-retrain "Training a model again on more recent data so it keeps up with a changing world.") a large AI model on all policy documents.
>
> **What this chapter builds:** A guide to which approach fits which job: a small specialised model for high-volume sorting of notes (cheap and [accurate](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.")); a general AI model given instructions for one-off questions; and searching the documents at question time, rather than retraining, for facts that change.
>
> **Goes in → comes out:** A [labelled](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") sample of notes → a cheap, accurate note classifier
>
> **Why it matters to Bernoulli Re:** Picks the cheapest approach that does each job well, instead of one expensive approach for everything.
>
> **Next:** Chapter 11: what drives AI cost and behaviour.
>
> **My update for the tech lead, in plain language:** *For high-volume reading of adjusters' notes I'm using a small model trained on our own labelled examples rather than calling a big general AI model each time. It's cheaper and more accurate for this one job. I need about a few thousand labelled examples from the business to train it.*

New words in this chapter, explained in the glossary:[BERT and GPT (two kinds of language model)](glossary.md#g-bert)[Encoder and decoder models](glossary.md#g-encdec)[Large language model (LLM)](glossary.md#g-llm)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Prompt and prompt engineering](glossary.md#g-prompt)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Retraining](glossary.md#g-retrain)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Label (outcome)](glossary.md#g-label)[Transformer and attention](glossary.md#g-transformer)[Encoder, vision encoder and projector](glossary.md#g-encoders)[Token](glossary.md#g-token)[Attention heads, layers and parameters](glossary.md#g-multihead)[Classification and regression](glossary.md#g-classreg)[Embedding](glossary.md#g-embedding)[Reranker and top-k](glossary.md#g-rerank)[Zero-shot, few-shot](glossary.md#g-zeroshot)[Hallucination](glossary.md#g-hallucination)[ReAct, function calling and structured output](glossary.md#g-react)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[Parsing](glossary.md#g-parse)[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[Latency](glossary.md#g-latency)[Chunking](glossary.md#g-chunk)[CI/CD, tests and regression suites](glossary.md#g-cicd)[Drift](glossary.md#g-drift)[Precision and recall](glossary.md#g-precrec)[Cross-encoder and bi-encoder (two towers)](glossary.md#g-crossenc)

The team split into camps. One wanted a fine-tuned BERT to classify adjuster notes. One wanted GPT-style prompts for everything. One wanted to fine-tune an LLM on the whole policy library. All three were right about something, and the trick is knowing which problem each one solves.

![Sherlock Holmes and Scheherazade](../art/bert.svg)

> **The muse: Sherlock Holmes and Scheherazade.** Sherlock Holmes reconstructs the missing fact from clues on *every* side of it: before the crime and after it. That's BERT, filling in a masked word using the whole sentence, and it's why it's so good at understanding. Scheherazade, in the *Thousand and One Nights*, survives by telling a story that can only go forward, one word, one night at a time, never revealing the ending. That's a decoder-only LLM.
>
> **The bridge.** The detective understands but doesn't narrate. The storyteller narrates but only ever sees the past. The same split decides when to fine-tune a small encoder (classify, extract, rank) and when to prompt a large decoder (write, explain, converse).

### How BERT works

BERT (Devlin et al., 2018) is a [Transformer](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") **[encoder](glossary.md#g-encoders "An encoder turns an input (text, an image) into a list of numbers that captures its meaning. A vision encoder does this for images. A projector is a small translator that reshapes the vision encoder's numbers into the format a language model expects.") only**: every [token](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") attends to every other token, left and right, in every layer. BERT-base has 12 layers, hidden size 768, 12 [heads](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") and about 110M parameters. BERT-large has 24 layers, 1,024 hidden and about 340M. Text is split into WordPiece tokens, with a `[CLS]` token in front and `[SEP]` between segments, and the input is capped at 512 tokens. It's pre-trained on two tasks:

    L_MLM = −Σ_{i ∈ masked} log p(xᵢ | x_unmasked)

*Masked language modelling: choose 15% of tokens, replace 80% of those with \[MASK\], 10% with a random token, and leave 10% unchanged. Predict the originals.*

The second task was next-sentence prediction, which RoBERTa later showed adds little. To use BERT, you put a small head on the `[CLS]` vector (or on each token, for named-entity recognition) and fine-tune the whole thing on labelled data. A decoder-only LLM instead learns by predicting every next token from the ones before it:

    L_causal = −Σ_t log p(x_t | x_<t)

*Every position is a training signal, and generation is the same operation as training.*

|                    | BERT (encoder-only)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Decoder-only LLM                                                                                                                                                                                                                                                |
|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Context per token  | Bidirectional                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Left-to-right (causal)                                                                                                                                                                                                                                          |
| Good at            | [Classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many)."), NER, [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers."), [rerankers](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top."). Cheap and fast. | Generation, reasoning in text, [few-shot](glossary.md#g-zeroshot "Zero-shot: the model handles a task it was never specifically trained for, guided only by the instruction. Few-shot: it's shown a handful of examples in the instruction first.") via prompts |
| Adapting to a task | Needs labelled data and fine-tuning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Often just a prompt (in-context learning)                                                                                                                                                                                                                       |
| Main limitations   | Can't generate fluently; 512-token limit; \[MASK\] appears in pre-training but never in real use; only ~15% of tokens give a training signal; smaller scale                                                                                                                                                                                                                                                                                                                                                                                                             | Expensive, slower, can [hallucinate](glossary.md#g-hallucination "When an AI model states something false with confidence, often a plausible-sounding detail it made up."), unidirectional per layer                                                            |

### Prompt engineering, RAG or fine-tuning?

| Approach           | Changes                 | Use it when                                                                                               | Don't when                                                                     |
|--------------------|-------------------------|-----------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| Prompt engineering | The instructions        | Always first: minutes to iterate, zero training cost, good baseline                                       | You need knowledge the model doesn't have, or rock-solid consistency at volume |
| RAG                | What the model can read | Knowledge is private, changes often, or needs citations and permissions                                   | The gap is behaviour or style, not facts                                       |
| Fine-tuning        | The weights             | Behaviour, format, tone, domain language, a narrow task at scale, or making a small model match a big one | The facts change weekly, or you have no labelled data or evaluation set        |

Modern fine-tuning is usually parameter-efficient. LoRA (Hu et al., 2021) freezes W and learns a low-rank update:

    W′ = W + (α / r) · B A,   B ∈ ℝ^{d×r}, A ∈ ℝ^{r×d}, r ≪ d

*2dr trainable parameters instead of d². B starts at zero, so training begins exactly at the pretrained model.*

### The code

```python
# BERT's masked-LM corruption, and LoRA: fine-tuning by learning a low-rank update
import numpy as np
rng = np.random.default_rng(22)
MASK, VOCAB = 103, 30_522                       # bert-base-uncased: [MASK] id, vocab size

def mlm_mask(ids, p=0.15):
    """Pick 15% of positions to predict. Of those: 80% -> [MASK], 10% -> random, 10% unchanged."""
    ids, labels = ids.copy(), np.full_like(ids, -100)        # -100 = ignored by the loss
    chosen = rng.random(ids.shape) < p
    labels[chosen] = ids[chosen]
    r = rng.random(ids.shape)
    ids[chosen & (r < 0.8)] = MASK
    swap = chosen & (r >= 0.8) & (r < 0.9)
    ids[swap] = rng.integers(1000, VOCAB, swap.sum())
    return ids, labels

tokens = rng.integers(1000, VOCAB, size=(64, 128))           # 64 sequences of 128 tokens
x, y = mlm_mask(tokens)
print(f"positions that carry a training signal: {np.mean(y != -100):.1%}  (causal LM: 100%)")

# LoRA: W' = W + (alpha / r) * B @ A, only A and B are trained
d, r, alpha = 768, 8, 16
W = rng.normal(0, 0.02, (d, d))                              # frozen pretrained weight
A = rng.normal(0, 0.01, (r, d))                              # trainable
B = np.zeros((d, r))                                         # trainable, zero-init
h = rng.normal(size=(d,))
out = W @ h + (alpha / r) * (B @ (A @ h))
print("at init LoRA output == base output:", np.allclose(out, W @ h))
print(f"trainable params per matrix: full {d*d:,} vs LoRA {2*d*r:,} ({2*d*r/(d*d):.1%})")
```

📄 [`code/10-bert/c22_bert_lora.py`](../code/10-bert/c22_bert_lora.py). Output when run:

    positions that carry a training signal: 15.4%  (causal LM: 100%)
    at init LoRA output == base output: True
    trainable params per matrix: full 589,824 vs LoRA 12,288 (2.1%)

### Prompting techniques

| Technique                                                                                                                                                                                                                                                                                                                                          | What it is                                                                                                                                                                                                                                                                                                                                                                                      | Use it for                                                                                                                                                              |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Zero-shot, with clear instructions                                                                                                                                                                                                                                                                                                                 | Role, task, constraints, delimiters around data, output format                                                                                                                                                                                                                                                                                                                                  | Always the starting point                                                                                                                                               |
| Few-shot (in-context learning)                                                                                                                                                                                                                                                                                                                     | A handful of input → output examples in the prompt                                                                                                                                                                                                                                                                                                                                              | Formats, labels, edge cases                                                                                                                                             |
| [Structured output](glossary.md#g-react "Ways an AI uses tools. Function calling: the model outputs a precise request to run a named tool with arguments. ReAct: the model alternates reasoning ('I need the policy') and acting (calling a tool). Structured output: the answer is forced into a fixed format like a form, so code can read it.") | A [JSON](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.") schema or constrained decoding | Anything [parsed](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.") by code |
| Chain-of-thought                                                                                                                                                                                                                                                                                                                                   | Ask for reasoning before the answer (Wei et al., 2022)                                                                                                                                                                                                                                                                                                                                          | Multi-step problems. Reasoning models now do this internally.                                                                                                           |
| Self-consistency                                                                                                                                                                                                                                                                                                                                   | Sample several reasoning paths, majority-vote the answers                                                                                                                                                                                                                                                                                                                                       | Accuracy, plus a confidence signal                                                                                                                                      |
| Decomposition and prompt chaining                                                                                                                                                                                                                                                                                                                  | Split into steps (least-to-most), each its own prompt                                                                                                                                                                                                                                                                                                                                           | Long workflows, easier debugging                                                                                                                                        |
| ReAct                                                                                                                                                                                                                                                                                                                                              | Interleave reasoning with [tool calls](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.") and observations                                                                                                                          | Agents (Chapter 24)                                                                                                                                                     |
| Self-critique, reflection                                                                                                                                                                                                                                                                                                                          | Draft, critique, revise                                                                                                                                                                                                                                                                                                                                                                         | Quality on open-ended writing                                                                                                                                           |
| Retrieval-augmented                                                                                                                                                                                                                                                                                                                                | Ground the prompt in retrieved sources                                                                                                                                                                                                                                                                                                                                                          | Facts (Chapter 12)                                                                                                                                                      |
| Automatic optimisation                                                                                                                                                                                                                                                                                                                             | Search over prompts and examples against an eval set (for example DSPy)                                                                                                                                                                                                                                                                                                                         | When prompts get brittle                                                                                                                                                |

```python
# Prompting techniques as code: few-shot + structured output, then self-consistency voting
import json, random
from collections import Counter

EXAMPLES = [("Water came through the ceiling from the flat above.", "escape_of_water"),
            ("Burglars forced the back door and took jewellery.", "theft"),
            ("A chip pan caught light and the kitchen was gutted.", "fire")]

def few_shot_prompt(note, cot=False):
    parts = ["SYSTEM: You classify UK household claim notes. Reply as JSON: "
             '{"peril": one of [escape_of_water, theft, fire, storm, other], "reason": short string}']
    for text, label in EXAMPLES:                                   # few-shot: show, don't tell
        parts.append(f"NOTE: {text}\nJSON: {json.dumps({'peril': label, 'reason': '...'})}")
    if cot:                                                        # chain-of-thought instruction
        parts.append("Think step by step about the cause before choosing.")
    parts.append(f"NOTE: {note}\nJSON:")
    return "\n\n".join(parts)

def self_consistency(sample, prompt, n=7):
    """Sample n reasoning paths at temperature > 0, majority-vote the final answers."""
    votes = Counter(json.loads(sample(prompt))["peril"] for _ in range(n))
    answer, count = votes.most_common(1)[0]
    return answer, count / n, dict(votes)                         # agreement doubles as confidence

random.seed(28)
def fake_llm(prompt):                                              # stand-in for a T > 0 model call
    return json.dumps({"peril": random.choices(["storm", "escape_of_water"], [0.7, 0.3])[0], "reason": "..."})

p = few_shot_prompt("High winds lifted roof tiles and rain soaked the loft.", cot=True)
print(p.splitlines()[0][:72] + " ...")
print("prompt has", p.count("NOTE:"), "notes (3 examples + 1 query)")
print("self-consistency:", self_consistency(fake_llm, p))
```

📄 [`code/10-bert/c28_prompting.py`](../code/10-bert/c28_prompting.py). Output when run:

    SYSTEM: You classify UK household claim notes. Reply as JSON: {"peril":  ...
    prompt has 4 notes (3 examples + 1 query)
    self-consistency: ('storm', 1.0, {'storm': 7})

### ⚖️ The trade-off card

**Why this**

Go in order: first instruct a general model, then give it documents for knowledge, and only retrain it to change its behaviour. A small specialised model stays best for high-volume sorting, at a fraction of the cost.

**Where it breaks**

- Facts trained into a model go out of date and can't be referenced.
- Instructions grow so long they become impossible to maintain.
- Giving it documents can't teach it a new output format.
- Small models can't read very long documents in one go.

**How you'd know it's getting worse**

- All three approaches are tested on the same set of questions.
- Cost and speed are tracked per thousand requests.
- Every change to the instructions is tested automatically before release.
- The specialised model's accuracy is watched as the business changes.

#### ⚙️ The technical version, for the interview

**Why this**

A ladder, in order: prompt, then RAG for knowledge, then fine-tune for behaviour. A fine-tuned BERT stays the right tool for high-volume classification, because it's a fraction of the cost and [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") of an LLM.

**Where it breaks**

- Fine-tuning facts into weights: they go stale and can't be cited.
- Prompts that grow into unmaintainable novels.
- RAG can't teach a new output format.
- BERT can't handle 50-page documents without [chunking](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.").

**How you'd know it's getting worse**

- The same evaluation set for all three approaches.
- Cost and latency per 1,000 requests.
- Prompt-change regressions caught in [CI](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.").
- A fine-tuned model's accuracy decaying as the domain [drifts](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.").

### 🎤 Say it in the room

> "Definition: BERT is an encoder-only Transformer, bidirectional in every layer, pre-trained with masked language modelling, so it predicts hidden tokens from both sides. You adapt it with a small head on \[CLS\] and fine-tuning. How and why it differs: decoder-only LLMs are trained causally on every next token, so they generate and can learn from prompts. BERT can't generate, is capped at 512 tokens, only learns from about 15% of positions, and needs labelled data per task. But it's cheap and excellent for classification, NER, embeddings and reranking. Trade-off for adaptation: I prompt first because it's cheapest. I add RAG when the gap is knowledge, meaning private, changing or needing citations. I fine-tune, usually with LoRA, when the gap is behaviour, format or cost at scale. They combine, and I decide on one shared eval set."

### Follow-ups they'll ask

Why does BERT use the 80/10/10 trick?  
\[MASK\] never appears at fine-tune time. Sometimes keeping or randomising the token forces the model to build good representations of every token, not just of masks.

Can you fine-tune to add knowledge?  
Partly, but it's unreliable to [recall](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged."), can't be cited or permissioned, and goes stale. Use RAG for facts and fine-tuning for form.

What's a [cross-encoder](glossary.md#g-crossenc "Two ways to compare a question with a document. A bi-encoder (two towers) turns each into numbers separately and compares the numbers, which is fast enough for millions of documents. A cross-encoder reads the question and document together, which is far more accurate but too slow for more than a shortlist.")?  
A BERT-style model reading query and passage together and outputting a relevance score. That's the reranker in Chapter 17.

---
[← Chapter 9](09-transformers.md) · [Contents](../README.md#chapters) · [Chapter 11 →](11-llm.md)
