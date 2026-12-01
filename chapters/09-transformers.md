[← Chapter 8](08-fraud.md) · [Contents](../README.md#chapters) · [Chapter 10 →](10-bert.md)

# Chapter 9 · Reading the adjusters' notes: attention, and the matrices that must not match

*Asked in: AI Eng · Round 1 · Q2 · Wipro · Round 1 · Q1 · Accenture GenAI · R1 · Q3 · Accenture AI/ML · R2 · Q3 · Core-18 · Q12*

> Explain the [Transformer](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") architecture. What happens if the query, key, and value weight matrices are identical?

> Explain the Transformer architecture. What happens when you change the number of [encoder](glossary.md#g-encoders "An encoder turns an input (text, an image) into a list of numbers that captures its meaning. A vision encoder does this for images. A projector is a small translator that reshapes the vision encoder's numbers into the format a language model expects.") or [decoder](glossary.md#g-encdec "Encoder models (like BERT) read text and produce an understanding of it. Decoder models (like GPT) generate text. Encoder-decoder models do both, for tasks like translation.") layers?

> How do Transformers work, and why is attention important?

> **📁 The case file · Chapter 9** · claims stage: **Read**
>
> **The business problem:** The strongest warning signs are written in adjusters' free-text notes, which the scoring model cannot read.
>
> **What this chapter builds:** An explanation of the technology behind modern AI [language models](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write."): how a model reads a sentence by working out which words relate to which.
>
> **Goes in → comes out:** Adjusters' notes and policy text → information a model can use
>
> **Why it matters to Bernoulli Re:** Unlocks the information in notes, reports and policy wordings that the numbers alone miss.
>
> **Next:** Chapter 10: tailoring language models to insurance.
>
> **My update for the tech lead, in plain language:** *Some of the best warning signs are in adjusters' notes, which our table-based model can't read. I'm adding a language model to turn that text into signals the main model can use. The cost is extra computing; the benefit is information we currently ignore.*

New words in this chapter, explained in the glossary:[Transformer and attention](glossary.md#g-transformer)[Encoder, vision encoder and projector](glossary.md#g-encoders)[Encoder and decoder models](glossary.md#g-encdec)[Large language model (LLM)](glossary.md#g-llm)[Reranker and top-k](glossary.md#g-rerank)[Threads, processes and the GIL](glossary.md#g-threads)[Token](glossary.md#g-token)[Scaling, normalising, encoding and imputation](glossary.md#g-preprocessing)[BERT and GPT (two kinds of language model)](glossary.md#g-bert)[Embedding](glossary.md#g-embedding)[Positional encoding (RoPE, ALiBi)](glossary.md#g-positional)[Attention heads, layers and parameters](glossary.md#g-multihead)[Activation function (ReLU) and residual connections](glossary.md#g-activation)[Dropout, label smoothing and normalisation](glossary.md#g-dropout)[Flamingo-style model (cross-attention into a frozen LLM)](glossary.md#g-flamingo)[Softmax, sigmoid and logits](glossary.md#g-softmax)[Loss function (scoring the model's mistakes)](glossary.md#g-loss)[Label (outcome)](glossary.md#g-label)[Bagging, leaves, splits and Gini](glossary.md#g-bagging)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Bias and variance](glossary.md#g-biasvar)[Cosine similarity and dot product](glossary.md#g-cosine)[Training, gradient and backpropagation](glossary.md#g-gradient)[SVM, KNN, naive Bayes and kernels](glossary.md#g-svmknn)[Overfitting (memorising)](glossary.md#g-overfitting)[GPU and CPU](glossary.md#g-gpu)[Training, validation and test data](glossary.md#g-split)[Quantisation and distillation](glossary.md#g-quantisation)[Latency](glossary.md#g-latency)[Variance, covariance and eigenvectors](glossary.md#g-covariance)[Context window](glossary.md#g-context)[KV cache](glossary.md#g-kvcache)

The best fraud signal wasn't in the table. It was in free text: "insured changed their account of events twice". To read it, every model we use from here on, embedders, [rerankers](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") and LLMs, is a Transformer (Vaswani et al., 2017, "Attention Is All You Need").

![Narcissus at the pool](../art/transformers.svg)

> **The muse: Narcissus at the pool.** In Ovid's *Metamorphoses*, Narcissus looks into a still pool, falls in love with his own reflection, and can't look away. Tie W_Q = W_K and every token becomes Narcissus. Its query is its key, so its best match is its own reflection (Cauchy–Schwarz guarantees the mirror flatters), and attention collapses onto the diagonal.
>
> **The bridge.** Separate projections are what let a token look *outward*. The question it asks (Q) differs from the face it shows (K), so "their" can go looking for "insured" instead of gazing at itself. Attention is meant to be curiosity, not vanity.

### The architecture

> **💡 In plain words**
>
> A Transformer [processes](glossary.md#g-threads "Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async.") text in four stages. First, each [token](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") (word piece) is turned into a list of numbers, with information added about its position in the sentence. Second, those numbers pass through a stack of identical blocks. In each block, tokens first exchange information with each other (**self-attention**), then each token is processed on its own (a small feed-forward network). Shortcut connections and [normalisation](glossary.md#g-preprocessing "Preparing data before modelling. Scaling or standardising puts numbers on comparable scales; encoding turns categories (like 'sector') into numbers; imputation fills in missing values sensibly.") keep the numbers stable through many blocks.
>
> Third, there are three variants. **Encoder-only** models (like [BERT](glossary.md#g-bert "BERT-style models read a whole text in both directions and are good at understanding and sorting it. GPT-style models write text one piece at a time and are good at generating answers.")) let every token see the whole text, which suits understanding and search. **Decoder-only** models (like GPT) let each token see only what came before it, which suits writing. **Encoder-decoder** models do both, for tasks like translation. Fourth, the output layer turns the final numbers into a probability for every possible next token.

- **Tokens to vectors.** Token [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") plus position information: sinusoidal or learned in the original, rotary ([RoPE](glossary.md#g-positional "Attention on its own doesn't know word order, so models add information about each token's position. RoPE and ALiBi are two popular ways to do it, and they affect how well a model copes with longer text than it was trained on.")) in most modern LLMs.
- **A stack of identical blocks**, each with two sub-layers: [multi-head](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") self-attention (tokens exchange information), then a position-wise feed-forward network (each token is processed alone). Each sub-layer is wrapped in a [residual connection](glossary.md#g-activation "An activation function adds a bend (non-linearity) after each layer so the network can learn curved, complex patterns; ReLU is the most common. Residual connections let information skip past layers, which makes very deep networks trainable.") and [layer normalisation](glossary.md#g-dropout "Techniques that make neural networks train more steadily and generalise better. Dropout randomly switches off parts of the network during training. Label smoothing stops the model being 100% certain. Normalisation keeps the numbers inside each layer in a stable range."). Modern models normalise before the sub-layer (pre-norm) for stable deep training.
- **Three families.** Encoder-only (BERT; embedders and rerankers) sees the whole sequence. Decoder-only (GPT-style LLMs) uses a causal mask, so each token sees only the past. Encoder-decoder (the original, and T5) adds [cross-attention](glossary.md#g-flamingo "A design, named after DeepMind's 2022 Flamingo model, that adds vision to an existing language model without retraining it. The language model is 'frozen' (left unchanged). New layers are slotted in between its layers, and they let the text look at the image through cross-attention."), where decoder queries attend to encoder keys and values.
- **Output.** A linear layer and a [softmax](glossary.md#g-softmax "A model's raw output scores are called logits. A sigmoid squashes a single score into a probability between 0 and 1. Softmax turns a list of scores into probabilities that add up to 1.") over the vocabulary, trained with [cross-entropy](glossary.md#g-loss "The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller.") (Chapter 3 again).

### The maths

> **💡 In plain words**
>
> Each token produces three things: a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what will I pass on if someone chooses me?"). They're made by multiplying the token's numbers by three learned matrices, W_Q, W_K and W_V.
>
> Read the attention formula as: compare every query with every key (QKᵀ) to get relevance scores; shrink them slightly (divide by √d_k) so they don't become extreme; turn each row into percentages that add up to 100% (softmax); then give each token a weighted mix of everyone's values.
>
> Rosa's version: a customer (query) scans the [labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") on every shelf (keys), decides how interested she is in each, and [leaves](glossary.md#g-bagging "Inside tree models: each split asks one yes/no question; a leaf is the final answer at the end of a branch. Gini and information gain measure how well a split separates the cases. Bagging trains each tree on a random resample of the data, which is how a random forest is built.") with a basket weighted towards the shelves she liked most (values).
>
> **Multi-head** means doing this several times in [parallel](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply."), so different heads can track different relationships. Every token compares itself with every other, so the cost grows with the square of the text length, which is why long documents are expensive.

    Q = XW_Q,  K = XW_K,  V = XW_V    Attention = softmax(QKᵀ / √d_k) V

*Query: what am I looking for? Key: what do I offer? Value: what do I hand over if chosen?*

Why divide by √d_k? If query and key entries have unit [variance](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two."), their [dot product](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated.") has variance d_k. Large scores push the softmax into saturation, where [gradients](glossary.md#g-gradient "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.") vanish, and the scaling keeps the variance near 1. **Multi-head** attention runs h of these in parallel on smaller subspaces and concatenates them through W_O, so different heads can track syntax, coreference or position. The cost is O(n² d) in sequence length, which is why long contexts are expensive and why FlashAttention-style [kernels](glossary.md#g-svmknn "Classic classification methods. SVM (support vector machine) draws the widest possible boundary between two groups; a kernel lets it draw curved boundaries. KNN (k-nearest neighbours) labels a case by looking at the most similar past cases. Naive Bayes combines simple word or feature probabilities.") matter.

### Why attention matters

> **💡 In plain words**
>
> Four reasons attention replaced older designs.
>
> **No bottleneck:** older models squeezed a whole sentence into one fixed summary before using it, like [memorising](glossary.md#g-overfitting "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.") a recipe and then cooking from memory. Attention lets the model glance back at any word whenever it needs to. **Short paths:** any two words can connect directly, however far apart they are, instead of passing a message along a long chain where it fades. **Parallel training:** all positions are processed at once, which is what made training on internet-scale text practical. **Context-dependent meaning:** what a word pays attention to depends on the sentence, so "bank" links to "river" in one sentence and to "loan" in another.

- **No bottleneck.** Recurrent networks squeeze a whole sentence into one fixed-size hidden state. Attention (introduced for translation by Bahdanau et al., 2014) lets every output look back at every input.
- **Short paths.** Any two tokens interact in one step, rather than through n recurrent steps where gradients vanish.
- **Parallel training.** All positions are computed at once on [GPUs](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models."), which is what made training on internet-scale data feasible.
- **Dynamic, content-based weighting.** What a word attends to depends on the sentence. "Bank" attends differently near "river" than near "loan".

### Changing the number of encoder or decoder layers

> **💡 In plain words**
>
> What happens if you add or remove layers?
>
> The formula estimates each layer's size: roughly 12 × d² numbers, where d is the width of the model. So the model's size, cost and memory all grow in step with the number of layers.
>
> **More layers** let the model build more abstract understanding: lower layers pick up grammar and nearby words, higher layers pick up meaning and long-range links. The price is more time, more memory, a need for more data, and harder training, with diminishing returns. Research shows you should grow the model and its [training data](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") together.
>
> **Fewer layers** are faster and cheaper but less capable. Training a small model to copy a big one ([distillation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.")) recovers most of the gap: DistilBERT keeps about 97% of BERT's quality with half the layers.
>
> The asymmetry: the encoder runs once per input, but the decoder runs once per word it writes. So a deep encoder with a shallow decoder can keep quality while generating much faster.

    params per layer ≈ 4d² (attention) + 8d² (FFN, 4d hidden) = 12d²

*Parameters, compute and memory grow linearly with depth. Each layer can build a more abstract representation from the one below.*

- **More layers:** more capacity and more levels of abstraction. Lower layers capture local and syntactic patterns, higher layers capture semantics and long-range relations. The costs: linear growth in [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") and memory, needing more data (or overfitting), harder optimisation (pre-norm and learning-rate warm-up become essential), and diminishing returns. Scaling-law work (Kaplan et al., 2020; Hoffmann et al., 2022, "Chinchilla") says to grow parameters and training tokens together.
- **Fewer layers:** faster and cheaper, with less capacity. Distillation recovers much of the gap. DistilBERT halves BERT-base's 12 layers to 6 and keeps about 97% of its GLUE score while running about 60% faster.
- **Encoder versus decoder depth isn't symmetric.** The encoder runs once per input, in parallel. The decoder runs once per generated token. So decoder depth dominates generation latency, and "deep encoder, shallow decoder" (Kasai et al., 2021) keeps translation quality with much faster decoding. More encoder layers improve understanding of the input. More decoder layers improve the quality of what's generated.

### The trick question: W_Q = W_K = W_V = W

> **💡 In plain words**
>
> The question: what if the three matrices that make queries, keys and values were the same matrix?
>
> **Relevance becomes mutual.** If "its" finds "company" relevant, "company" automatically finds "its" equally relevant, but language is one-directional; a pronoun looks for its noun, not the other way round. **Every word prefers itself.** Mathematically, each word's score with itself tends to be the largest, so attention collapses into each word mostly looking at itself and gathering little context. **Less expressive:** the model can no longer express "pay attention to things unlike me". **"How to find me" and "what I carry" become the same thing**, so they can't specialise.
>
> It still trains, because other parts of the network partly compensate, and it saves parameters, but quality usually drops. The formulas show why: the score matrix becomes symmetric (S = Sᵀ) and capped by each word's own size.

    S = QKᵀ = (XW)(XW)ᵀ  ⇒  S = Sᵀ,  S ⪰ 0,  sᵢⱼ ≤ ‖qᵢ‖ ‖qⱼ‖

*A Gram matrix: symmetric and positive semi-definite, and bounded by Cauchy–Schwarz.*

- **Relevance becomes symmetric.** The raw score of i looking at j equals j looking at i. Language is directional: "their" should look for "insured", but "insured" has no reason to look back. (After the row-wise softmax the weights aren't exactly symmetric, but the underlying preference is.)
- **Tokens fall in love with themselves.** A token's self-score is ‖qᵢ‖², and Cauchy–Schwarz caps every other score at ‖qᵢ‖‖qⱼ‖. Unless a neighbour has a much larger norm, the diagonal wins, so attention collapses towards the identity and tokens stop gathering context.
- **Less expressive.** The general bilinear form W_Q W_Kᵀ can be any matrix of rank up to d_k. Tied weights force it to be WWᵀ, symmetric and positive semi-definite, so you can't express "attend away from things like me".
- **Value tied to matching.** What a token hands over is the same vector used to match it. The representations for "how to find me" and "what I carry" can't specialise.
- **It still trains.** Residuals, the feed-forward layers and several heads compensate partly, and you save parameters. But quality drops. Real precedent: Reformer (2020) shared Q and K to make hashing-based attention work, and had to stop tokens attending to themselves for exactly this reason.

> 🎛️ **Interactive figure:** Toggle tied weights and watch the diagonal take over. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#transformers).

### The code

```python
# Chapter 7: self-attention, then the same thing with W_Q = W_K = W_V
import numpy as np
rng = np.random.default_rng(7)
n, d = 6, 16
X = rng.normal(size=(n, d))                       # 6 token embeddings

def attention(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(K.shape[1])             # scaled dot-product scores
    A = np.exp(S - S.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)                   # row-wise softmax
    return A @ V, S, A

def report(name, S, A):
    self_wins = np.sum(A.argmax(1) == np.arange(n))
    print(f"{name:>9}: scores symmetric={np.allclose(S, S.T)}  "
          f"tokens attending most to themselves={self_wins}/{n}  "
          f"mean self-weight={np.diag(A).mean():.2f}")

Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
_, S, A = attention(X, Wq, Wk, Wv); report("separate", S, A)
W = rng.normal(size=(d, d)) / np.sqrt(d)
_, S, A = attention(X, W, W, W);   report("shared", S, A)

# Why: with one W, S = (XW)(XW)^T is a Gram matrix -> symmetric, PSD,
# and by Cauchy-Schwarz s_ij <= ||q_i|| ||q_j||, so the diagonal tends to win.
print("eigenvalues of shared S >= 0:", np.all(np.linalg.eigvalsh(S) > -1e-9))
```

📄 [`code/09-transformers/c07_attention.py`](../code/09-transformers/c07_attention.py). Output when run:

     separate: scores symmetric=False  tokens attending most to themselves=3/6  mean self-weight=0.25
       shared: scores symmetric=True  tokens attending most to themselves=6/6  mean self-weight=0.61
    eigenvalues of shared S >= 0: True

### ⚖️ The trade-off card

**Why this**

This design lets the model learn that relationships between words have a direction: what a word is looking for differs from what it offers to others.

**Where it breaks**

- Cost grows very quickly with the length of the text.
- There's a fixed limit on how much text it can read at once.
- It may handle text longer than it was trained on badly.
- Where the model 'looks' is not a reliable explanation of why it answered.

**How you'd know it's getting worse**

- Quality falls as inputs get longer on long-document tests.
- Training stops improving.
- Internal signs that the model has stopped paying attention to the right words.

#### ⚙️ The technical version, for the interview

**Why this**

Separate projections let "what I'm looking for" differ from "what I advertise" and from "what I hand over". That asymmetry is what lets attention model directed relations.

**Where it breaks**

- Quadratic cost in sequence length.
- Fixed [context windows](glossary.md#g-context "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.").
- Positional schemes that don't extrapolate past training lengths.
- Attention weights are not explanations.

**How you'd know it's getting worse**

- Attention entropy collapsing, with every head attending to itself or to one sink token.
- Loss plateaus.
- Quality falling with input length on long-context evals.

### 🎤 Say it in the room

> "A Transformer embeds tokens, adds position, then stacks blocks of multi-head self-attention and a feed-forward network, each wrapped in a residual and layer norm. Attention is softmax of Q K-transpose over root d_k, times V. Queries ask, keys advertise, values carry the content, and root d_k stops the softmax saturating. Encoders see everything, decoders are causally masked, and encoder-decoders add cross-attention. Adding layers adds capacity and abstraction at linear cost in latency, memory and data needs. Decoder depth hurts most, because it runs once per generated token, so deep-encoder, shallow-decoder is a known trade. If W_Q, W_K and W_V are identical, the score matrix becomes a Gram matrix, XW times its transpose. It's symmetric and positive semi-definite, so relevance becomes mutual rather than directional. By Cauchy–Schwarz each token tends to attend mostly to itself, and the value can't differ from the matching representation. It still trains, but it's less expressive. Reformer shared Q and K and had to mask self-attention for exactly this reason."

### Follow-ups they'll ask

Why layer norm and residuals?  
Residuals give gradients a direct path through deep stacks. Layer norm keeps activations at a stable scale. Pre-norm makes very deep training stable.

What's a [KV cache](glossary.md#g-kvcache "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation.")?  
During generation, keys and values of past tokens don't change, so you store them and compute attention only for the new token. It trades memory for speed (Chapter 26).

Why multiple heads?  
Each head attends in its own subspace, so the model can track several relations at once for about the same cost as one big head.

---
[← Chapter 8](08-fraud.md) · [Contents](../README.md#chapters) · [Chapter 10 →](10-bert.md)
