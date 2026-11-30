[Contents](../README.md#chapters) · [Chapter 1 →](01-pipeline.md)

# Prelude · Before the first model: the map of machine learning

*Asked in: Accenture · Round 1 · Q1 · Accenture · Round 1 · Q2 · Accenture AI/ML · R2 · Q8 · Bain · R1 · Q3*

> What is the difference between Traditional Machine Learning and Deep Learning?

> Explain the different types of Machine Learning algorithms.

> Explain core machine learning concepts and their practical applications.

> **📁 The case file · Prelude** · claims stage: **Notify**
>
> **The business problem:** The claims director asks whether this project is "AI", "machine learning" or "deep learning", and which one each part of it needs.
>
> **What this chapter builds:** A plain map of the main types of machine learning and which business question each one answers: learning from past examples with known outcomes, finding unusual cases when there are no known outcomes, reading text and images, and choosing between actions.
>
> **Goes in → comes out:** Each business question → the type of technique that suits it
>
> **Why it matters to Bernoulli Re:** Picking the wrong type of technique wastes months. This sets the plan before any money is spent.
>
> **Next:** Chapter 1: getting the data right.
>
> **My update for the tech lead, in plain language:** *I've mapped each part of the project to the type of technique it needs, so we don't use a heavy AI model where a simple statistical one will do. Nothing is built yet, so the only risk is choosing wrongly, which this map is meant to prevent. I'd like you to confirm the split before I start on the data.*

On day one the claims director asked the question every executive asks: "Are we doing AI, machine learning or deep learning?" The honest answer was "all three, in different places, for different reasons". This prelude draws the map so the rest of the course has somewhere to sit.

![Linnaeus and the tree of methods](../art/foundations.svg)

> **The muse: Linnaeus and the tree of methods.** In 1735 Carl Linnaeus published a slim book that sorted all of nature into kingdoms, classes, orders and genera. Suddenly a naturalist meeting a strange new creature knew which questions to ask first. Machine learning needs the same family tree: is there a label (supervised)? No label (unsupervised)? A label hidden in the data itself (self-supervised)? Or only a reward for acting (reinforcement)?
>
> **The bridge.** Deep learning isn't a new branch. It's a way of growing *any* branch, by learning the features instead of designing them. Classify the problem first, then pick the tool: interviewers want the taxonomy before the species.

### Traditional ML versus deep learning

    traditional: ŷ = f_θ( φ(x) ), φ designed by people   ·   deep: ŷ = f_L ∘ … ∘ f₁(x), every layer learned

*The difference is who builds the features. In traditional ML an expert writes φ ("days from loss to report", "claims in the last year"). A deep network learns its own representations, layer by layer, straight from raw inputs.*

|                  | Traditional ML                                            | Deep learning                                                             |
|------------------|-----------------------------------------------------------|---------------------------------------------------------------------------|
| Features         | Hand-engineered from domain knowledge                     | Learned representations (embeddings)                                      |
| Best on          | Tabular, structured data (claims tables)                  | Unstructured data: text, images, audio (adjuster notes, photos of damage) |
| Data needed      | Hundreds to millions of rows                              | Large datasets, or a pre-trained model to fine-tune                       |
| Compute          | CPU, minutes                                              | GPU, hours to weeks (or an API)                                           |
| Interpretability | Coefficients, tree splits, SHAP                           | Harder: post-hoc explanations                                             |
| Examples         | Logistic regression, random forest, XGBoost, SVM, k-means | MLPs, CNNs, RNNs, Transformers, LLMs                                      |

### Deep learning essentials: the architectures

| Architecture       | Built for                        | Key idea                                                                                                     |
|--------------------|----------------------------------|--------------------------------------------------------------------------------------------------------------|
| MLP (feed-forward) | Fixed-size vectors               | Stacked linear layers + non-linearities, trained by backprop (Chapter 3)                                     |
| CNN                | Images, grids                    | Small shared filters slide over the input: locality and translation equivariance; pooling builds hierarchies |
| RNN, LSTM, GRU     | Sequences (historically)         | A hidden state carried step by step; LSTM gates fight vanishing gradients                                    |
| Transformer        | Sequences, now almost everything | Attention instead of recurrence (Chapter 9)                                                                  |
| Autoencoder, VAE   | Compression, anomalies           | Squeeze through a bottleneck and reconstruct                                                                 |
| GAN, diffusion     | Generating images and audio      | Adversarial game; learning to denoise (Chapter 14)                                                           |
| GNN                | Graphs                           | Nodes aggregate messages from neighbours (fraud rings, Chapter 8)                                            |

**Training essentials:** sensible initialisation (He or Xavier), normalisation (batch or layer norm), dropout and weight decay, learning-rate schedules with warm-up, early stopping, mixed precision, and transfer learning (start from a pre-trained model, then fine-tune).

### The AI engineer's map: role, ecosystem, skills

A **data scientist** finds and measures signal. An **ML engineer** trains and ships models. An **MLOps or platform engineer** runs the machinery. An **AI engineer** builds products on top of foundation models: retrieval, prompts, agents, evaluation, serving and cost control, and increasingly does a bit of all four. The ecosystem has layers: model providers and open-weight models; frameworks (PyTorch, Hugging Face, LangChain, LangGraph, LlamaIndex); data and retrieval (vector databases, search engines, feature stores); evaluation and observability (RAGAS, LangSmith, Phoenix); and serving (vLLM, Triton, Kubernetes). The skills interviews test map onto this course: Python and data (Chapter 30), ML and DL fundamentals (Part I), LLMs and RAG (Part II), agents (Part III), and production (Part IV).

### The families of machine learning

- **Supervised:** learn x → y from labelled examples. *Classification* (is this claim leakage?) and *regression* (what will this claim cost?). Algorithms: linear and logistic regression, k-nearest neighbours, naive Bayes, SVMs, decision trees, random forests, gradient boosting, neural networks.
- **Unsupervised:** find structure without labels. *Clustering* (k-means, DBSCAN, hierarchical), *dimensionality reduction* (PCA, UMAP), *anomaly detection* (isolation forest, autoencoders), *density estimation*.
- **Semi-supervised:** a few labels plus many unlabelled examples, the normal state of fraud data.
- **Self-supervised:** the data supplies its own labels: hide a word and predict it. This is how BERT and GPT pre-train (Chapter 10), and why LLMs exist at all.
- **Reinforcement learning:** learn actions from rewards over time (Chapter 22).

Families also split by *how* they learn: parametric versus non-parametric, generative (models p(x, y)) versus discriminative (models p(y \| x)), and single models versus ensembles.

### The code: one dataset, several families

```python
# Prelude: the families of machine learning, on one claims dataset
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=6_000, n_features=12, n_informative=6,
                           weights=[0.95], random_state=0)
X = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)

# SUPERVISED: learn a mapping x -> y from labelled examples
lin = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)                 # traditional ML
mlp = MLPClassifier((64, 32), max_iter=400, random_state=0).fit(X_tr, y_tr)  # a (small) deep net
for name, m in [("logistic regression", lin), ("neural network", mlp)]:
    print(f"supervised   {name:<20} PR-AUC {average_precision_score(y_te, m.predict_proba(X_te)[:, 1]):.3f}")

# UNSUPERVISED: find structure with no labels
segments = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)
print("unsupervised k-means segment sizes:", np.bincount(segments).tolist())
odd = IsolationForest(random_state=0).fit(X).decision_function(X) < -0.05
print(f"unsupervised anomalies flagged: {odd.sum()}  (leakage rate among them {y[odd].mean():.1%} vs {y.mean():.1%})")

# SELF-SUPERVISED: invent the labels from the data itself (mask a word, predict it) -> how
#   BERT and GPT pre-train, chapter 8. REINFORCEMENT: learn from rewards for actions -> chapter 18.
```

📄 [`code/00-prelude/c00_ml_map.py`](../code/00-prelude/c00_ml_map.py). Output when run:

    supervised   logistic regression  PR-AUC 0.755
    supervised   neural network       PR-AUC 0.802
    unsupervised k-means segment sizes: [1566, 1451, 1734, 1249]
    unsupervised anomalies flagged: 100  (leakage rate among them 11.0% vs 5.4%)

### ⚖️ The trade-off card

**Why this**

Match the technique to the data and the question. For tables of numbers with known outcomes, a family of methods built from many simple decision rules usually works best. For text, images or audio, use a large pre-trained AI model. With no known outcomes, look for unusual cases first and have people check them.

**Where it breaks**

- Heavy AI models used on small tables of numbers usually do worse than simpler methods, and cost more.
- Hand-written rules can't keep up with free text or images.
- Groupings found without known outcomes can be accidents of the settings, not real patterns.

**How you'd know it's getting worse**

- Keep a simple method in every comparison as a yardstick.
- If an expensive model's advantage over the simple one shrinks, so does the case for paying for it.
- Check that groupings stay the same when the analysis is re-run.

#### ⚙️ The technical version, for the interview

**Why this**

Pick the family from the data and the question. Tabular with labels: start with gradient boosting. Text, images or audio: deep learning, usually a pre-trained model. No labels: clustering or anomaly detection to triage what to label first.

**Where it breaks**

- Deep learning on small tabular data usually loses to trees and costs more.
- Hand-crafted features can't keep up with raw text or images.
- Unsupervised "segments" can be artefacts of scaling and k.

**How you'd know it's getting worse**

- A simple baseline (logistic regression) kept in every comparison.
- If the deep model's gain over it shrinks, so does the case for its cost.
- Cluster stability across seeds and samples.

### 🎤 Say it in the room

> "Definition: traditional ML learns from features people design. Deep learning stacks many neural layers that learn the features themselves from raw data. How and why: that's why deep learning dominates text, images and audio, and why it needs more data, more compute and pre-training, while traditional models like gradient boosting still win on most tabular problems and are easier to explain. For the families: supervised learns from labels, classification or regression. Unsupervised finds structure: clustering, dimensionality reduction, anomalies. Semi-supervised mixes the two. Self-supervised creates labels from the data itself, which is how LLMs pre-train. Reinforcement learning learns actions from rewards. The trade-off: choose by data type, label availability and the need for explanation, not by fashion, and always keep a simple baseline."

### Follow-ups they'll ask

Is an LLM supervised or unsupervised?  
Pre-training is self-supervised (next-token prediction). Instruction tuning is supervised. RLHF adds reinforcement learning from a learned reward.

Generative or discriminative?  
Discriminative models learn p(y \| x) directly (logistic regression). Generative models learn how the data itself is produced, p(x, y) or p(x) (naive Bayes, LLMs), so they can sample new data.

---
[Contents](../README.md#chapters) · [Chapter 1 →](01-pipeline.md)
