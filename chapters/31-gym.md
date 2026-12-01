[← Chapter 30](30-dsa.md) · [Contents](../README.md#chapters) · [Chapter 32 →](32-casebook.md)

# Chapter 31 · The coding gym: write it cold, test it, explain it

*Asked in: AIMLInterviews · ML coding (41 problems) · AIMLInterviews · DSA patterns*

> Implement the classics from scratch: linear and [logistic regression](glossary.md#g-lr "Logistic regression is the classic simple model for yes/no outcomes. Ridge (L2) and lasso (L1) are versions that penalise large weights to avoid overfitting; lasso can switch unhelpful features off entirely. Huber is a version that isn't thrown by extreme values.") with [gradient](glossary.md#g-gradient "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.") descent, a decision-tree split, 2-D [convolution](glossary.md#g-cnn "A convolutional neural network scans an image with small filters that detect patterns (edges, textures, shapes), building up from simple to complex."), [perceptron](glossary.md#g-svmknn "Classic classification methods. SVM (support vector machine) draws the widest possible boundary between two groups; a kernel lets it draw curved boundaries. KNN (k-nearest neighbours) labels a case by looking at the most similar past cases. Naive Bayes combines simple word or feature probabilities."), linear SVM, Naive Bayes, matrix factorisation, a boosting step, leakage-free preprocessing, macro metrics; [TF-IDF](glossary.md#g-tfidf "An old, simple way to score how important a word is to a document: frequent in this document, rare across all documents."), [BPE](glossary.md#g-bpe "A tokenizer splits text into tokens. Byte-pair encoding (BPE) is the usual method: it starts from single characters and repeatedly merges the most frequent pairs, so common words become one token and rare words are split into pieces."), [positional encodings](glossary.md#g-positional "Attention on its own doesn't know word order, so models add information about each token's position. RoPE and ALiBi are two popular ways to do it, and they affect how well a model copes with longer text than it was trained on."), a [KV cache](glossary.md#g-kvcache "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation."), padding masks; and the [agent](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.") plumbing (argument [validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test)."), permissions, a bounded tool loop).

> **📁 The case file · Chapter 31** · claims stage: **Run & improve**
>
> **The business problem:** Interviews also ask you to write the core machine-learning methods by hand.
>
> **What this chapter builds:** Short, tested implementations of the standard methods, to practise until you can write them from memory.
>
> **Goes in → comes out:** A blank page → the core methods, written from memory
>
> **Why it matters to Bernoulli Re:** Shows you understand how the tools work, not just how to use them.
>
> **Next:** Chapter 32: system design questions.
>
> **My update for the tech lead, in plain language:** *Interview practice only: writing the core methods from scratch, with tests.*

New words in this chapter, explained in the glossary:[Logistic regression, ridge and lasso](glossary.md#g-lr)[Training, gradient and backpropagation](glossary.md#g-gradient)[Convolution (CNN)](glossary.md#g-cnn)[SVM, KNN, naive Bayes and kernels](glossary.md#g-svmknn)[TF-IDF](glossary.md#g-tfidf)[Tokenizer and BPE](glossary.md#g-bpe)[Positional encoding (RoPE, ALiBi)](glossary.md#g-positional)[KV cache](glossary.md#g-kvcache)[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[Training, validation and test data](glossary.md#g-split)[Softmax, sigmoid and logits](glossary.md#g-softmax)[Loss function (scoring the model's mistakes)](glossary.md#g-loss)[Reservoir sampling, Count-Min and Misra–Gries](glossary.md#g-sketch)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Transformer and attention](glossary.md#g-transformer)[Sampling, top-k, top-p and beam search](glossary.md#g-sampling)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[CLIP and contrastive learning](glossary.md#g-clip)[Diffusion, flow matching and classifier-free guidance](glossary.md#g-diffusion)[RLHF, reward model, PPO, DPO and GRPO](glossary.md#g-rlhf)[Cosine similarity and dot product](glossary.md#g-cosine)[Reranker and top-k](glossary.md#g-rerank)[Retry, backoff and circuit breaker](glossary.md#g-retry)[Idempotency](glossary.md#g-idempotency)[Attention heads, layers and parameters](glossary.md#g-multihead)[Bagging, leaves, splits and Gini](glossary.md#g-bagging)[Label (outcome)](glossary.md#g-label)[Heap, hash map, LRU cache, union-find and Big-O](glossary.md#g-dsa)[Hashing](glossary.md#g-hashing)[Queue](glossary.md#g-queue)[Overfitting (memorising)](glossary.md#g-overfitting)[Vanishing and exploding gradients, numerical stability](glossary.md#g-vanishing)[Classification and regression](glossary.md#g-classreg)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)

The AIMLInterviews guide lists 41 ML-coding problems. Between this chapter and earlier ones, the course now implements nearly all of them, each with tests. The rule of the gym: say the maths first, write the smallest correct version, test an edge case out loud, then state time and space. Earlier chapters already cover: stable [softmax](glossary.md#g-softmax "A model's raw output scores are called logits. A sigmoid squashes a single score into a probability between 0 and 1. Softmax turns a list of scores into probabilities that add up to 1.") and [cross-entropy](glossary.md#g-loss "The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller."), k-means++, [reservoir sampling](glossary.md#g-sketch "Techniques for data too large to keep. Reservoir sampling keeps a fair random sample from an endless stream. Count-Min and Misra–Gries estimate counts and most frequent items using little memory.") and [ROC-AUC](glossary.md#g-auc "Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare.") (Chapter 30); [attention](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") (Chapter 9); [sampling](glossary.md#g-sampling "Ways a model chooses each next token from its list of probabilities. Greedy: always the most likely. Top-k / top-p: pick randomly among only the most likely few. Beam search: keep several candidate sentences going and pick the best at the end.") and causal masks (Chapter 11); [LoRA](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") (Chapter 10); [contrastive](glossary.md#g-clip "Contrastive learning teaches a model by showing it pairs that match and pairs that don't, and pushing matches together and mismatches apart. CLIP (OpenAI, 2021) used it on hundreds of millions of image–caption pairs, so pictures and their descriptions end up with similar numbers.") loss and [classifier-free guidance](glossary.md#g-diffusion "Diffusion models create images (or other outputs) by starting from random noise and removing it step by step until a picture emerges. Flow matching is a newer, faster variant. Classifier-free guidance is a dial that controls how strictly the result follows the instruction.") (Chapter 14); [DPO](glossary.md#g-rlhf "Ways of teaching a language model preferred behaviour after its first training. RLHF: people compare pairs of answers, a reward model learns their preferences, and the language model is trained (often with PPO) to score well. DPO learns directly from the comparisons, more cheaply. GRPO and verifiable rewards train on tasks where answers can be automatically checked, like maths.") (Chapter 23); [cosine](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated.") [top-k](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") retrieval (Chapter 18); sliding-window memory (Chapter 25); [retries](glossary.md#g-retry "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down.") with [idempotency](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.") (Chapters 24 and 28).

![Milo of Croton and the calf](../art/gym.svg)

> **The muse: Milo of Croton and the calf.** Ancient writers tell of Milo of Croton, the six-time Olympic wrestler, who as a boy lifted a newborn calf onto his shoulders, then lifted it again every day as it grew, until he could carry a full-grown bull. The tale is probably legend, but it gave strength training its oldest principle: progressive overload.
>
> **The bridge.** Coding rounds are won the same way. Don't cram 350 problems the week before. Lift one calf a day: implement it from scratch, test it, re-lift the ones that beat you 48 hours later. By interview day the bull doesn't feel heavy.

### Classic ML, from scratch

> **💡 In plain words**
>
> The formulas you'll write by hand, in words. **Gradient descent:** move the [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") a small step against the slope of the error. **[Gini](glossary.md#g-bagging "Inside tree models: each split asks one yes/no question; a leaf is the final answer at the end of a branch. Gini and information gain measure how well a split separates the cases. Bagging trains each tree on a random resample of the data, which is how a random forest is built.") impurity:** how mixed a group is (0 means everyone has the same [label](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.")). **Hinge loss:** the penalty an SVM uses for points on the wrong side of, or too close to, the boundary. **Naive Bayes:** pick the class whose overall frequency, combined with how often each word appears in that class, is highest.

    GD: w ← w − η∇L   ·   Gini = 1 − Σ pₖ²   ·   hinge = max(0, 1 − y·f(x))   ·   NB: argmax_c log P(c) + Σ log P(wᵢ | c)

```python
# ML coding gym, classic ML: each one short enough to write in an interview, each one tested
import numpy as np
from collections import Counter
rng = np.random.default_rng(44)

def linreg_gd(X, y, lr=0.1, steps=500):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1])
    for _ in range(steps): w -= lr * 2 / len(y) * Xb.T @ (Xb @ w - y)     # ∇MSE
    return w

def logreg_gd(X, y, lr=0.5, steps=2000):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1])
    for _ in range(steps): w -= lr * Xb.T @ (1 / (1 + np.exp(-Xb @ w)) - y) / len(y)   # ∇CE = Xᵀ(p − y)
    return w

def best_split(x, y):
    """Gini impurity split on one feature: try midpoints between sorted unique values."""
    gini = lambda t: 1 - sum((c / len(t)) ** 2 for c in Counter(t).values()) if len(t) else 0
    best = (np.inf, None)
    for thr in (np.unique(x)[:-1] + np.unique(x)[1:]) / 2:
        l, r = y[x <= thr], y[x > thr]
        best = min(best, ((len(l) * gini(l) + len(r) * gini(r)) / len(y), thr))
    return best

def conv2d(img, k):
    """Valid cross-correlation (what deep-learning 'convolution' means)."""
    H, W = img.shape[0] - k.shape[0] + 1, img.shape[1] - k.shape[1] + 1
    return np.array([[np.sum(img[i:i + k.shape[0], j:j + k.shape[1]] * k) for j in range(W)] for i in range(H)])

def perceptron(X, y, epochs=20):                  # y in {-1, +1}
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            if yi * (xi @ w + b) <= 0: w += yi * xi; b += yi   # update only on mistakes
    return w, b

def linear_svm(X, y, lam=0.01, lr=0.01, epochs=200):      # hinge loss + L2, sub-gradient descent
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        m = y * (X @ w + b) < 1                            # points inside the margin
        w -= lr * (lam * w - (y[m, None] * X[m]).sum(0) / len(y)); b -= lr * (-y[m].sum() / len(y))
    return w, b

def multinomial_nb(docs, labels, query, alpha=1.0):
    vocab = sorted({w for d in docs for w in d.split()}); cls = sorted(set(labels)); scores = {}
    for c in cls:
        words = Counter(w for d, l in zip(docs, labels) if l == c for w in d.split())
        total = sum(words.values())
        scores[c] = np.log(labels.count(c) / len(labels)) + sum(          # log prior + log likelihoods
            np.log((words[w] + alpha) / (total + alpha * len(vocab))) for w in query.split() if w in vocab)
    return max(scores, key=scores.get)

def matrix_factorisation(R, k=2, lr=0.02, reg=0.02, epochs=500):
    U, V = rng.normal(0, 0.1, (R.shape[0], k)), rng.normal(0, 0.1, (R.shape[1], k))
    obs = np.argwhere(~np.isnan(R))
    for _ in range(epochs):
        for i, j in obs:
            e = R[i, j] - U[i] @ V[j]
            U[i], V[j] = U[i] + lr * (e * V[j] - reg * U[i]), V[j] + lr * (e * U[i] - reg * V[j])
    return U @ V.T

def boosting_step(y, F, fit_stump, eta=0.1):
    """One gradient-boosting step for squared error: fit the residual, take a small step."""
    residual = y - F                               # = −∂L/∂F for L = ½(y − F)²
    return F + eta * fit_stump(residual)

def standardise(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-12   # statistics from TRAIN only
    return (train - mu) / sd, (test - mu) / sd

def stratified_split(y, test_frac=0.2):
    test = np.concatenate([rng.permutation(np.where(y == c)[0])[: int(round(test_frac * np.sum(y == c)))] for c in np.unique(y)])
    return np.setdiff1d(np.arange(len(y)), test), test

def macro_f1(y, p):
    f1s = []
    for c in np.unique(y):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))                    # every class counts equally, however rare

# ---- tests
X = rng.normal(size=(200, 2)); y_lin = 3 + 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.1, 200)
assert np.allclose(linreg_gd(X, y_lin), [3, 2, -1], atol=0.05)
y_bin = (X[:, 0] + X[:, 1] > 0).astype(float); w = logreg_gd(X, y_bin)
assert np.mean(((np.c_[np.ones(200), X] @ w) > 0) == y_bin) > 0.95
assert abs(best_split(np.array([1, 2, 3, 10, 11, 12.]), np.array([0, 0, 0, 1, 1, 1]))[1] - 6.5) < 1e-9
assert conv2d(np.arange(16.).reshape(4, 4), np.array([[1, 0], [0, -1]])).tolist() == [[-5.0] * 3] * 3
ys = np.where(y_bin > 0, 1, -1); w, b = perceptron(X, ys); assert np.mean(np.sign(X @ w + b) == ys) > 0.95
w, b = linear_svm(X, ys); assert np.mean(np.sign(X @ w + b) == ys) > 0.95
assert multinomial_nb(["water leak ceiling", "burst pipe water", "kitchen fire smoke", "fire alarm smoke"],
                      ["water", "water", "fire", "fire"], "smoke in kitchen") == "fire"
R = np.array([[5, 4, np.nan], [4, np.nan, 1], [np.nan, 1, 5.]]); P = matrix_factorisation(R)
assert np.nanmax(np.abs(P - R)) < 0.5
F = boosting_step(np.array([1., 2, 3]), np.zeros(3), lambda r: r); assert np.allclose(F, [0.1, 0.2, 0.3])
a, b2 = standardise(np.array([[1.], [3.]]), np.array([[5.]])); assert np.isclose(b2[0, 0], 3.0)
tr, te = stratified_split(np.array([0] * 90 + [1] * 10)); assert np.sum(np.isin(te, range(90, 100))) == 2
assert abs(macro_f1(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0])) - 3 / 7) < 1e-9
print("classic gym: 13 implementations, all tests pass")
```

📄 [`code/31-gym/c44_classic_gym.py`](../code/31-gym/c44_classic_gym.py). Output when run:

    classic gym: 13 implementations, all tests pass

### Language-model pieces

> **💡 In plain words**
>
> Two building blocks you might be asked to write. **Positional encoding:** a pattern of sine and cosine waves at different speeds that gives each position in a sentence a unique fingerprint, so the model knows word order. **TF-IDF:** a word's importance in a document is how often it appears there, scaled down if it appears in many documents.

    PE(pos, 2i) = sin(pos / 10000^{2i/d}),  PE(pos, 2i+1) = cos(…)   ·   tf-idf = tf · log((1+N)/(1+df)) + 1

```python
# ML coding gym, language models: the small pieces inside every LLM stack
import math
from collections import Counter
import numpy as np

def tf_idf(docs):
    toks = [d.lower().split() for d in docs]; vocab = sorted({w for t in toks for w in t})
    df = Counter(w for t in toks for w in set(t)); N = len(docs)
    M = np.array([[Counter(t)[w] / len(t) * math.log((1 + N) / (1 + df[w]) + 1) for w in vocab] for t in toks])
    return M / np.linalg.norm(M, axis=1, keepdims=True), vocab

def bpe_learn(words, merges):
    """Byte-pair encoding: repeatedly merge the most frequent adjacent pair."""
    corpus = Counter(tuple(w) + ("</w>",) for w in words); rules = []
    for _ in range(merges):
        pairs = Counter()
        for sym, f in corpus.items():
            for a, b in zip(sym, sym[1:]): pairs[a, b] += f
        if not pairs: break
        best = max(pairs, key=pairs.get); rules.append(best); new = Counter()
        for sym, f in corpus.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best: out.append(sym[i] + sym[i + 1]); i += 2
                else: out.append(sym[i]); i += 1
            new[tuple(out)] += f
        corpus = new
    return rules, corpus

def sinusoidal_pe(n_pos, d):
    pos, i = np.arange(n_pos)[:, None], np.arange(d // 2)[None]
    ang = pos / 10_000 ** (2 * i / d)
    pe = np.zeros((n_pos, d)); pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe

class KVCache:
    """Append-only per layer: each new token adds one K and one V row, nothing is recomputed."""
    def __init__(self): self.K, self.V = [], []
    def step(self, q, k, v):
        self.K.append(k); self.V.append(v); K, V = np.array(self.K), np.array(self.V)
        s = K @ q / math.sqrt(len(q)); w = np.exp(s - s.max()); w /= w.sum()
        return w @ V                              # attention of the newest token over all cached ones

def pad_batch(seqs, pad_id=0):
    L = max(map(len, seqs))
    ids = np.array([s + [pad_id] * (L - len(s)) for s in seqs])
    mask = np.array([[1] * len(s) + [0] * (L - len(s)) for s in seqs])   # 0 = ignore in attention and loss
    return ids, mask

M, vocab = tf_idf(["flood damage to kitchen", "fire damage to kitchen", "flood in basement"])
assert M[0] @ M[2] > 0 and np.isclose(M[0] @ M[0], 1.0)
rules, corpus = bpe_learn(["low", "lower", "lowest", "low", "newest", "widest"], 4)
print("BPE merges:", rules)
pe = sinusoidal_pe(50, 16); assert pe.shape == (50, 16) and np.allclose(pe[0, 1::2], 1)
cache, rng = KVCache(), np.random.default_rng(45)
for t in range(5): out = cache.step(*rng.normal(size=(3, 8)))
assert len(cache.K) == 5 and out.shape == (8,)
ids, mask = pad_batch([[5, 6, 7], [8]]); assert ids.tolist() == [[5, 6, 7], [8, 0, 0]] and mask.sum() == 4
print("language-model gym: 5 implementations, all tests pass")
```

📄 [`code/31-gym/c45_lm_gym.py`](../code/31-gym/c45_lm_gym.py). Output when run:

    BPE merges: [('l', 'o'), ('lo', 'w'), ('e', 's'), ('es', 't')]
    language-model gym: 5 implementations, all tests pass

### Agent plumbing

> **💡 In plain words**
>
> Agent coding interviews don't test the AI; they test the ordinary code around it: check every input the AI provides, check the user is allowed to do it, limit the number of steps, never repeat an action with consequences, and pass errors back to the AI so it can correct itself.

Agentic coding rounds test the deterministic code around the model: validate every argument, check permissions, cap the steps, never repeat a side effect, and feed errors back so the model can recover.

```python
# ML coding gym, agentic: the control code around the model is where agents succeed or fail
import json

TOOLS = {
    "search_claims": {"schema": {"query": str, "k": int}, "roles": {"adjuster", "investigator"}, "side_effect": False},
    "refer_claim":   {"schema": {"claim_id": str, "reason": str}, "roles": {"adjuster"}, "side_effect": True},
}

def validate_args(tool, raw_json):
    """Never trust model JSON: parse, check required keys, types, and no extras."""
    try: args = json.loads(raw_json)
    except json.JSONDecodeError as e: return None, f"invalid JSON: {e.msg}"
    schema = TOOLS[tool]["schema"]
    if set(args) != set(schema): return None, f"expected keys {sorted(schema)}"
    bad = [k for k, t in schema.items() if not isinstance(args[k], t)]
    return (args, None) if not bad else (None, f"wrong types: {bad}")

def authorise(tool, role):                       # permission-aware registry
    return tool in TOOLS and role in TOOLS[tool]["roles"]

def run_agent(goal, policy, role, max_steps=5):
    """Bounded loop: plan -> act -> observe, with a step budget, validation, permissions and dedupe."""
    trace, done_effects = [], set()
    for step in range(max_steps):
        action = policy(goal, trace)              # the planner (an LLM in real life)
        if action["type"] == "final": return action["text"], trace
        tool = action["tool"]
        if not authorise(tool, role): trace.append(("denied", tool)); continue
        args, err = validate_args(tool, action["args"])
        if err: trace.append(("invalid", err)); continue          # feed the error back, let it retry
        key = (tool, json.dumps(args, sort_keys=True))
        if TOOLS[tool]["side_effect"] and key in done_effects: trace.append(("duplicate-skipped", tool)); continue
        done_effects.add(key); trace.append(("ok", tool, args))   # the executor (real tool call here)
    return "stopped: step budget exhausted", trace

script = iter([{"type": "tool", "tool": "search_claims", "args": '{"query": "seepage", "k": "5"}'},
               {"type": "tool", "tool": "search_claims", "args": '{"query": "seepage", "k": 5}'},
               {"type": "tool", "tool": "refer_claim", "args": '{"claim_id": "CLM-7", "reason": "pattern"}'},
               {"type": "tool", "tool": "refer_claim", "args": '{"claim_id": "CLM-7", "reason": "pattern"}'},
               {"type": "final", "text": "Referred CLM-7 to investigations."}])
answer, trace = run_agent("triage CLM-7", lambda g, t: next(script), role="adjuster")
for t in trace: print(" ", t)
print("answer:", answer)
loop_forever = lambda g, t: {"type": "tool", "tool": "search_claims", "args": '{"query": "x", "k": 1}'}
print("runaway agent ->", run_agent("x", loop_forever, "investigator")[0])
assert not authorise("refer_claim", "investigator")
```

📄 [`code/31-gym/c46_agent_gym.py`](../code/31-gym/c46_agent_gym.py). Output when run:

      ('invalid', "wrong types: ['k']")
      ('ok', 'search_claims', {'query': 'seepage', 'k': 5})
      ('ok', 'refer_claim', {'claim_id': 'CLM-7', 'reason': 'pattern'})
      ('duplicate-skipped', 'refer_claim')
    answer: Referred CLM-7 to investigations.
    runaway agent -> stopped: step budget exhausted

### The DSA patterns to drill

> **💡 In plain words**
>
> Coding problems fall into about 14 recurring patterns, and the table lists the clue in each question that gives the pattern away. For example, "sorted input" or "longest stretch where…" suggests two pointers or a [sliding window](glossary.md#g-dsa "Standard data structures. A hash map finds an item by key instantly. A heap keeps the largest (or smallest) item on top. An LRU cache keeps recently used items and drops the oldest. Union-find groups connected items. Big-O describes how running time grows with the size of the input."); "all combinations" suggests backtracking; "number of ways" suggests dynamic programming. The study advice: about 350 problems, mixed so the pattern isn't announced, 15–20 minutes each, and redo anything you missed within two days.

The guide's advice for the general coding round: about 350 problems (roughly 35% easy, 55% medium, 15% hard), mixed so the pattern isn't revealed, 15–20 minute time boxes, and a re-attempt within 48 hours of anything you missed. The 14 patterns, with the signal that gives each away:

| Pattern                                                                                                                                                                                                                                              | Signal in the question                                                            |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| Arrays, strings, [hashing](glossary.md#g-hashing "A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets.") | "Have we seen this before?", counting, grouping                                   |
| Two pointers, sliding window                                                                                                                                                                                                                         | Sorted input, contiguous subarray or substring, "longest/shortest with condition" |
| Stack, monotonic stack                                                                                                                                                                                                                               | Matching brackets, "next greater element", spans                                  |
| Binary search                                                                                                                                                                                                                                        | Sorted data, or "minimum value that satisfies…" (search the answer)               |
| Linked lists                                                                                                                                                                                                                                         | In-place reversal, cycle detection (fast and slow pointers)                       |
| Intervals                                                                                                                                                                                                                                            | Overlaps, merging, meeting rooms: sort by start                                   |
| Trees (BFS, DFS, BST)                                                                                                                                                                                                                                | Hierarchies, level order, validity, lowest common ancestor                        |
| Tries, heaps, priority [queues](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.")                                                                                 | Prefixes (typeahead), top-k, streaming medians, scheduling                        |
| Backtracking                                                                                                                                                                                                                                         | "All combinations / permutations / valid arrangements"                            |
| Graphs                                                                                                                                                                                                                                               | Connectivity, shortest path (BFS, Dijkstra), topological order                    |
| Advanced graphs, greedy                                                                                                                                                                                                                              | Minimum spanning trees, union-find (Chapter 8's fraud rings), interval scheduling |
| 1-D dynamic programming                                                                                                                                                                                                                              | "Number of ways", "max/min up to i" with overlapping subproblems                  |
| 2-D dynamic programming                                                                                                                                                                                                                              | Two sequences (edit distance, LCS), grids                                         |
| Maths, geometry, bits                                                                                                                                                                                                                                | Modulo, primes, XOR tricks, coordinates                                           |

### ⚖️ The trade-off card

**Why this**

Writing the core methods from scratch shows you understand them; tests prove the code works.

**Where it breaks**

- [Memorised](glossary.md#g-overfitting "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.") code without the reasoning falls apart at the first follow-up question.
- Forgetting edge cases or [numerical stability](glossary.md#g-vanishing "Problems in training deep networks. Vanishing gradients: the learning signal shrinks to nothing on its way back through the layers. Exploding: it grows out of control. Numerical stability means calculating in ways that don't break on very large or tiny numbers.").
- Practising volume without going back to what you got wrong.

**How you'd know it's getting worse**

- A log of misses by type.
- Time to a correct first version, tracked weekly.

#### ⚙️ The technical version, for the interview

**Why this**

Writing the classics from scratch proves you understand them; tests prove the code works; the pattern table turns 350 problems into 14 ideas.

**Where it breaks**

- Memorised code without the maths collapses at the first follow-up.
- Forgetting numerical stability, edge cases, or train-only statistics.
- Grinding volume without re-attempting misses.

**How you'd know it's getting worse**

- A miss log by pattern and by error type (pattern, implementation, complexity, communication, testing).
- Time to a correct first version, tracked weekly.

### 🎤 Say it in the room

> "Before I write it, here's the maths: for logistic [regression](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") the gradient of cross-entropy is X transpose times p minus y, over n. I'll vectorise it, initialise weights at zero, run gradient descent, and test on a separable toy set where [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") should exceed 95%. Edge cases: an all-one-class input, overflow in the exponential, so I'd clip or use a stable sigmoid. Time is O(steps × n × d), space O(d)."

---
[← Chapter 30](30-dsa.md) · [Contents](../README.md#chapters) · [Chapter 32 →](32-casebook.md)
