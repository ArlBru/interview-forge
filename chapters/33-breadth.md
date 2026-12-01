[← Chapter 32](32-casebook.md) · [Contents](../README.md#chapters) · [Finale →](99-finale.md)

# Chapter 33 · The breadth sprint: 48 quick answers

*Asked in: AIMLInterviews · ML breadth · / GenAI 2026 · Agentic-AI-Systems · 2026 update*

> The remaining breadth questions from the guides: stages of building a model, splits and [cross-validation](glossary.md#g-crossval "Testing a model several times on different slices of the data and averaging, so one lucky or unlucky slice doesn't decide the result."), missing data, outliers, sampling, trees, AdaBoost, LDA, Naive Bayes, MLE/MAP, GMMs, DBSCAN, HMMs, LSA, ICA, t-SNE, similarity metrics, CNNs, RNNs and LSTMs, dropout, seq2seq, word [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers."), transfer learning, [attention](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") variants, ALiBi, FlashAttention, [quantisation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.") methods, serving internals, decoding, benchmarks, preference-optimisation variants, context engineering, MCP vs A2A, [agent](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.") harnesses and agent evaluation.

> **📁 The case file · Chapter 33** · claims stage: **Run & improve**
>
> **The business problem:** Some interview rounds are rapid general-knowledge questions across [machine learning](glossary.md#g-ml "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound.").
>
> **What this chapter builds:** A deck of 48 short question-and-answer cards and 20 common patterns, filterable by topic.
>
> **Goes in → comes out:** A quick-fire round → short, correct answers
>
> **Why it matters to Bernoulli Re:** Covers the breadth that's hard to revise any other way.
>
> **Next:** The finale: telling your project story.
>
> **My update for the tech lead, in plain language:** *Interview practice only: quick-fire questions across machine learning.*

New words in this chapter, explained in the glossary:[Large language model (LLM)](glossary.md#g-llm)[Cross-validation](glossary.md#g-crossval)[Embedding](glossary.md#g-embedding)[Transformer and attention](glossary.md#g-transformer)[Quantisation and distillation](glossary.md#g-quantisation)[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[Machine learning, AI and deep learning](glossary.md#g-ml)[Label (outcome)](glossary.md#g-label)[Feature](glossary.md#g-feature)[Deployment, container and Docker](glossary.md#g-deploy)[Monitoring and alerts](glossary.md#g-monitoring)[Retraining](glossary.md#g-retrain)[Training, validation and test data](glossary.md#g-split)[Probability score and threshold (cut-off)](glossary.md#g-score)[Data leakage](glossary.md#g-leakage)[Bias and variance](glossary.md#g-biasvar)[Class imbalance (rare events)](glossary.md#g-imbalance)[Classification and regression](glossary.md#g-classreg)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Decision trees, random forests and gradient boosting](glossary.md#g-trees)[Supervised and unsupervised learning](glossary.md#g-supervised)[Statistical (classical) models: regression, GLMs, PCA](glossary.md#g-classical)[Calibration](glossary.md#g-calibration)[Regularisation](glossary.md#g-regularisation)[Clustering and anomaly detection](glossary.md#g-clustering)[Statistical significance and p-value](glossary.md#g-significance)[Drift](glossary.md#g-drift)[Training, gradient and backpropagation](glossary.md#g-gradient)[Token](glossary.md#g-token)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Dataset and snapshot](glossary.md#g-dataset)[Loss function (scoring the model's mistakes)](glossary.md#g-loss)[Caching](glossary.md#g-cache)[Precision and recall](glossary.md#g-precrec)[Batching](glossary.md#g-batching)[Latency](glossary.md#g-latency)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Golden set (evaluation set)](glossary.md#g-golden)[Reinforcement learning, reward and policy](glossary.md#g-rl)[Throughput](glossary.md#g-throughput)[Context window](glossary.md#g-context)[Retry, backoff and circuit breaker](glossary.md#g-retry)[Queue](glossary.md#g-queue)[p99 (the slowest 1%)](glossary.md#g-p99)

![Diderot's Encyclopédie](../art/breadth.svg)

> **The muse: Diderot's Encyclopédie.** Between 1751 and 1772, Denis Diderot and Jean le Rond d'Alembert published the *Encyclopédie*: tens of thousands of articles, from philosophy to the trades, organised by a tree of knowledge with three great branches (memory, reason and imagination) and linked by cross-references. It aimed to change the common way of thinking by making knowledge findable.
>
> **The bridge.** The breadth round is a miniature encyclopedia examination. You don't need every article by heart, but you need the tree in your head (which branch is this question on?) and a crisp entry for each: what it is, why it works, when it doesn't. Then the cross-references (“see Chapter 9”) carry you into depth.

Each card is answered in the house style: definition, then how and why, then the trade-off. Open a card to check yourself. Search or filter to drill one area, or press "Quiz mode" to close them all and test yourself cold.

Classic MLML versus traditional programming?

Traditional programming: humans write rules, data in → answers out. ML: examples in → the rules (a model) out. Use ML when rules are too many, fuzzy or changing; keep rules when they're simple, auditable and stable.

Classic MLWhat are the stages of building an ML model?

Frame the problem and metric → collect and [label](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") data → explore and clean → split (without leakage) → [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") → baseline → iterate on models → evaluate on held-out data → [deploy](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.") → [monitor](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") → [retrain](glossary.md#g-retrain "Training a model again on more recent data so it keeps up with a changing world."). Most of the time goes to data and evaluation, not modelling.

Classic MLWhy split into train, validation and test sets?

Train fits parameters, [validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") chooses hyperparameters and [thresholds](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it."), test estimates the final performance once. Reusing the test set for decisions [leaks](glossary.md#g-leakage "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.") it and inflates results. Split by time or group when the data demands it (Chapter 1).

Classic MLWhat is cross-validation, and how do you choose k?

Rotate which fold is held out and average the scores: a lower-variance estimate than one split. k = 5 or 10 is the usual trade-off: larger k means less [bias](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.") but more compute and correlated folds. Use stratified folds for [imbalance](glossary.md#g-imbalance "When one outcome is far rarer than the other, which is true of fraud, failures and market shocks."), and time-series splits for temporal data.

Classic MLHow do you handle missing or corrupted data?

First ask why it's missing (at random or informative?). Options: drop, impute (median, model-based), add a missing-indicator feature, or use models that handle NaNs natively (GBDTs). Detect corruption with schema and range checks. Fit imputers on train only.

Classic MLHow do you handle outliers?

Decide whether they're errors or rare truths (fraud, catastrophe claims are real!). Fix errors; for real extremes use robust losses (Huber), transforms (log), capping, or tree models; for detection tasks, the outliers are the signal.

Classic MLSampling: uniform, stratified, reservoir?

Uniform: every row equally likely. Stratified: preserve class or segment proportions (vital for rare classes). Reservoir: a uniform sample of k from a stream of unknown length in O(k) memory (Chapter 31).

Classic MLHow does a decision tree train, and when does it stop?

Greedily choose the split that most reduces impurity (Gini or entropy for classes, variance for [regression](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).")), recurse. Stop at max depth, min samples per leaf or min gain; prune back with cost-complexity pruning on validation data. Single trees are interpretable but high-variance.

Classic MLWhat is AdaBoost?

Boosting by re-weighting: each new weak learner focuses on examples the previous ones got wrong; learners vote with weights based on their [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless."). It's [gradient boosting](glossary.md#g-trees "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.") with an exponential loss, sensitive to label noise.

Classic MLLDA (linear discriminant analysis)?

A generative classifier assuming Gaussian classes with shared covariance, giving a linear boundary; also a [supervised](glossary.md#g-supervised "Supervised learning learns from past examples where the right answer is known. Unsupervised learning looks for structure, such as groups or oddities, when no answers are recorded.") dimensionality reduction maximising between-class over within-class variance. Unlike [PCA](glossary.md#g-classical "Long-established statistical methods: fitting lines and curves to data (regression and GLMs), and summarising many variables into a few main directions (PCA)."), it uses labels. (Not to be confused with LDA topic models.)

Classic MLHow does Naive Bayes work, and why is it 'naive'?

Bayes' rule with the assumption that features are independent given the class, so the likelihood factorises into a product. Wrong in reality, yet strong for text classification with little data; probabilities are poorly [calibrated](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?").

Classic MLMLE versus MAP?

MLE picks parameters maximising the likelihood of the data; MAP adds a prior and maximises the posterior. L2 [regularisation](glossary.md#g-regularisation "Deliberately limiting how complicated a model can become, so it learns general patterns rather than noise.") = Gaussian prior, L1 = Laplace prior. With lots of data they converge.

Classic MLGaussian mixture models and EM?

Model data as a weighted sum of Gaussians; EM alternates E-step (soft-assign points to components) and M-step (re-estimate means, covariances, weights). A soft, probabilistic k-means that handles elliptical [clusters](glossary.md#g-clustering "Clustering groups similar cases together without being told the groups. Anomaly detection finds cases that don't fit any normal pattern.").

Classic MLDBSCAN and hierarchical clustering?

DBSCAN grows clusters from dense regions (eps, min_samples), finds arbitrary shapes and labels noise, no k needed; struggles with varying density. Hierarchical builds a tree of merges (dendrogram); cut at any level; O(n²) memory.

Classic MLHidden Markov models and Viterbi?

Hidden states evolve as a Markov chain and emit observations. Transition and emission probabilities define the model; the Viterbi algorithm finds the most likely hidden state sequence by dynamic programming in O(T·S²). Used historically in speech and tagging.

Classic MLLSA (latent semantic analysis)?

Truncated SVD of a term–document matrix (often TF-IDF), giving low-dimensional 'topics' where synonyms land close. An early, linear ancestor of embeddings.

Classic MLICA versus PCA? And t-SNE?

PCA finds uncorrelated directions of maximum variance; ICA finds statistically independent sources (the cocktail-party problem). t-SNE is a non-linear 2-D visualisation preserving local neighbourhoods: good pictures, but distances between clusters mean little.

Classic MLSimilarity metrics: Euclidean, Manhattan, cosine, Mahalanobis?

Euclidean: straight-line distance (scale-sensitive). Manhattan: sum of absolute differences (robust to single large deviations). Cosine: angle only, ignores magnitude (text and embeddings). Mahalanobis: distance in units of the data's covariance, accounts for correlation (anomaly detection).

Classic MLR-squared and p-values?

R² is the share of variance explained (can rise just by adding features; use adjusted R² or validation). A [p-value](glossary.md#g-significance "A way to judge whether a difference is real or could easily be chance. The p-value is the probability of seeing a difference this large if there were really no difference.") is P(data this extreme \| null true), not P(null true). Small p with a tiny effect can be useless; report effect sizes and intervals.

Classic MLTypes of distribution shift?

Covariate shift: P(x) changes. Label/prior shift: P(y) changes. Concept [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable."): P(y\|x) changes. Detect with drift tests and segment performance; handle by retraining, re-weighting, or new features (Chapter 27).

Classic MLHow do you measure feature importance?

Model-specific (coefficients, impurity importance, biased toward high-cardinality), permutation importance on held-out data, or SHAP values (consistent, local and global). Correlated features split importance between them, so interpret carefully.

Deep learningHow does a CNN work?

Small learned filters slide across the image computing local dot products (shared weights, translation equivariance); stacking with pooling builds edges → textures → parts → objects. Far fewer parameters than a dense layer on raw pixels.

Deep learningWhy do RNNs struggle, and how do LSTMs help?

[Backpropagation](glossary.md#g-gradient "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.") through time multiplies many Jacobians, so gradients vanish or explode over long sequences. LSTMs add a cell state with gates (input, forget, output) giving an additive path for gradients. Transformers replaced both for most tasks.

Deep learningWhat does dropout do?

Randomly zeroes activations during training (rate p), preventing co-adaptation; acts like training an ensemble of thinned networks. Off at inference (with scaling). In LSTMs apply it to non-recurrent connections or use variational dropout.

Deep learningSeq2seq models?

An encoder reads the input sequence into representations; a decoder generates the output [token](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") by token. Attention between them removed the fixed-vector bottleneck, and Transformers generalised it.

Deep learningWord embeddings (word2vec, GloVe)?

Dense vectors learned so words in similar contexts get similar vectors (skip-gram, CBOW, co-occurrence factorisation). One vector per word, regardless of context; contextual embeddings from Transformers fixed polysemy.

Deep learningWhat is transfer learning?

Start from a model [pre-trained](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") on a large [dataset](glossary.md#g-dataset "A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards."), then fine-tune (all or some layers) on your task. It needs far less labelled data; risks are domain mismatch and forgetting.

Deep learningActivation for multi-label (non-exclusive) classes?

A sigmoid per class with binary [cross-entropy](glossary.md#g-loss "The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller.") each, not a softmax (which forces classes to compete and sum to 1).

LLMsMHA versus MQA versus GQA versus MLA?

MHA: K and V per head. MQA: one shared K/V (smallest [cache](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again."), some quality loss). GQA: K/V shared per group (the common compromise). MLA (DeepSeek): compresses K/V into a low-rank latent, shrinking the cache further.

LLMsALiBi versus RoPE, and long-context extension?

ALiBi adds a distance-proportional penalty to attention scores (extrapolates simply). RoPE rotates Q and K by position (relative positions); position interpolation and YaRN rescale RoPE to stretch context beyond training length, with some long-range degradation.

LLMsWhat is FlashAttention?

An exact attention algorithm that tiles Q, K, V into on-chip SRAM and never materialises the n × n matrix in GPU memory. Same result; far less memory traffic, so faster and able to handle longer sequences.

LLMsPre-norm, RMSNorm, SwiGLU?

Pre-norm normalises before each sub-layer (stabler deep training). RMSNorm drops the mean-centring of LayerNorm (cheaper, works as well). SwiGLU is a gated feed-forward activation that improves quality per parameter.

LLMsPTQ versus QAT; GPTQ and AWQ?

Post-training quantisation converts a trained model (fast, some loss); quantisation-aware training simulates low [precision](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.") during training (better quality, costlier). GPTQ uses second-order error compensation; AWQ protects the weights tied to large activations. Always gate on an eval set.

LLMsPaged attention, continuous batching, prefill/decode disaggregation?

PagedAttention stores the KV cache in pages (like virtual memory), eliminating fragmentation. Continuous [batching](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") admits new requests every step instead of waiting for a batch to finish. Disaggregation runs compute-bound prefill and memory-bound decode on separate pools.

LLMsBeam search, repetition penalty, constrained decoding?

Beam search keeps the b best partial sequences (good for translation, bland for chat). Repetition penalties down-weight already-used tokens. Constrained decoding masks tokens that would break a grammar or JSON schema, guaranteeing valid structure.

LLMsWhat is test-time compute?

Spending more inference compute per question (longer reasoning chains, sampling and voting, search with a verifier) to raise accuracy, the basis of reasoning models. Trades [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") and cost for quality; route only hard questions to it.

LLMsRAG versus long context versus fine-tuning for adding knowledge?

[RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references."): changing, private, citable knowledge at scale. Long context: a few documents, ad hoc, but cost grows with tokens and mid-context recall weakens. Fine-tuning: behaviour and format, not volatile facts (Chapter 10).

LLMsHow are LLMs benchmarked?

Knowledge and reasoning (MMLU, GPQA), coding and agents (SWE-bench, HumanEval), pairwise human preference (Arena-style Elo). Benchmarks saturate and leak into training data, so build task-specific [golden](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.") sets.

LLMsKTO, ORPO, SimPO, DAPO, RLAIF?

Variants of preference optimisation: KTO uses unpaired good/bad labels; ORPO folds preference into SFT with an odds-ratio term; SimPO drops the reference model with a length-normalised [reward](glossary.md#g-rl "Learning to make a sequence of decisions by trying actions and seeing their results. The reward is the score for each outcome; the policy is the learned rule for what to do in each situation."); DAPO refines GRPO-style RL for long reasoning; RLAIF uses AI-generated preferences (Chapter 23).

LLMsWhy did Llama adopt GQA?

At serving time the KV cache, not compute, limits batch size and context. GQA cuts KV memory by the group factor with little quality loss versus MHA, so [throughput](glossary.md#g-throughput "How many requests a system can handle in a given time.") and [context length](glossary.md#g-context "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.") rise.

LLMsRed-teaming and jailbreak robustness?

Systematically attacking the model (manual and automated) with harmful requests, role-play, encoding tricks and injections; measure attack success rate, fix with training, filters and architecture, and re-test every release.

AgentsWhat is context engineering?

Designing everything that enters the model's window (instructions, retrieved data, tool results, memory, history) and its order, size and freshness. Many agent failures are context failures: missing, stale, noisy or too long.

AgentsMCP versus A2A?

MCP (Model Context Protocol) standardises how an agent connects to tools and data sources. A2A (agent-to-agent) standardises how independent agents discover each other and delegate tasks. Tools versus peers.

AgentsWhat is an agent harness?

The runtime around the model: context management, tool registry and execution, state and memory, policies and permissions, [retries](glossary.md#g-retry "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down."), tracing and evaluation hooks. Increasingly where reliability is won or lost.

AgentsHow do you evaluate an agent?

In layers (model, tool, memory, agent, orchestration, system, application) and dimensions (task success, efficiency, cost, output quality, tool use, coordination, UX, human-AI collaboration, safety, business impact). Use trajectory traces, LLM judges calibrated on human labels, scenario suites and stress tests.

AgentsWorkflow or agent?

Use a fixed workflow when the steps are known: cheaper, testable, auditable. Use an agent when the path depends on what it finds. Most production systems are workflows with a few agentic decision points.

ProductionTTFT, TPOT and p99?

Time to first token (prefill plus [queueing](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.")) drives perceived speed; time per output token drives total duration; [p99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") is the tail users complain about. Optimise each with different levers (prefix caching, batching, speculative decoding).

ProductionHow do you stay up to date in ML?

A short, deliberate diet: one or two newsletters, papers with code for your area, release notes of the models and libraries you use, and reproducing one idea a month on your own data. Depth on what you ship beats breadth on headlines.

### ⚖️ The trade-off card

**Why this**

Quick-fire questions are fast filters. A clear three-sentence answer with one trade-off shows depth without eating into the design round.

**Where it breaks**

- Reciting definitions with no 'why' or 'when not'.
- Over-answering a quick question.
- Knowing a little about everything but a lot about nothing.

**How you'd know it's getting worse**

- Count the cards you can't answer in 30 seconds and practise those first.
- Re-test two days later.

#### ⚙️ The technical version, for the interview

**Why this**

Breadth questions are fast filters. A crisp three-sentence answer with a trade-off signals depth without stealing time from the design round.

**Where it breaks**

- Reciting definitions with no "why" or "when not".
- Over-answering a quick question.
- Breadth without one area of genuine depth.

**How you'd know it's getting worse**

- In quiz mode, count the cards you can't answer in 30 seconds; re-drill those first.
- Re-test 48 hours later.

---
[← Chapter 32](32-casebook.md) · [Contents](../README.md#chapters) · [Finale →](99-finale.md)
