[← Chapter 3](03-loss.md) · [Contents](../README.md#chapters) · [Chapter 5 →](05-trees.md)

# Chapter 4 · The classical toolkit: regression, SVM, KNN and PCA

*Asked in: Accenture AI/ML · R2 · Q2 · Accenture AI/ML · R2 · Q4 · Accenture AI/ML · R2 · Q9*

> Explain [PCA](glossary.md#g-classical "Long-established statistical methods: fitting lines and curves to data (regression and GLMs), and summarising many variables into a few main directions (PCA).") and its practical applications.

> What are the different [regression](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") techniques?

> Explain [SVM](glossary.md#g-svmknn "Classic classification methods. SVM (support vector machine) draws the widest possible boundary between two groups; a kernel lets it draw curved boundaries. KNN (k-nearest neighbours) labels a case by looking at the most similar past cases. Naive Bayes combines simple word or feature probabilities.") and KNN.

> **📁 The case file · Chapter 4** · claims stage: **Triage**
>
> **The business problem:** The actuaries already estimate claim costs with well-understood statistical models and want to know where [machine learning](glossary.md#g-ml "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound.") adds anything.
>
> **What this chapter builds:** Uses those established methods where they work best: estimating the expected cost of a claim, finding past claims similar to a new one, sorting adjusters' notes into categories, and shrinking large data files so they're cheaper to store.
>
> **Goes in → comes out:** Claim details → expected cost, similar past claims, smaller data files
>
> **Why it matters to Bernoulli Re:** Simple, explainable methods are often good enough and are easier to defend to regulators.
>
> **Next:** Chapter 5: choosing the main model.
>
> **My update for the tech lead, in plain language:** *Before using anything complex, I tested the simple, well-established methods. They're good enough for several jobs and much easier to explain to the claims director and to regulators, so I'm keeping them there. Where they fall short, the next chapter's model takes over.*

New words in this chapter, explained in the glossary:[Statistical (classical) models: regression, GLMs, PCA](glossary.md#g-classical)[Classification and regression](glossary.md#g-classreg)[SVM, KNN, naive Bayes and kernels](glossary.md#g-svmknn)[Machine learning, AI and deep learning](glossary.md#g-ml)[Decision trees, random forests and gradient boosting](glossary.md#g-trees)[Gaussian, Poisson and Bernoulli distributions](glossary.md#g-distributions)[Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)](glossary.md#g-ann)[Embedding](glossary.md#g-embedding)[Vector database and index](glossary.md#g-vectordb)[Attention heads, layers and parameters](glossary.md#g-multihead)[Logistic regression, ridge and lasso](glossary.md#g-lr)[p99 (the slowest 1%)](glossary.md#g-p99)[Feature](glossary.md#g-feature)[Outliers, z-score and IQR](glossary.md#g-outliers)[Neural network](glossary.md#g-neural)[Cosine similarity and dot product](glossary.md#g-cosine)[TF-IDF](glossary.md#g-tfidf)[Calibration](glossary.md#g-calibration)[Bias and variance](glossary.md#g-biasvar)[Scaling, normalising, encoding and imputation](glossary.md#g-preprocessing)[Supervised and unsupervised learning](glossary.md#g-supervised)[Clustering and anomaly detection](glossary.md#g-clustering)[A/B test and shadow mode](glossary.md#g-abtest)[Variance, covariance and eigenvectors](glossary.md#g-covariance)[Training, gradient and backpropagation](glossary.md#g-gradient)[Overfitting (memorising)](glossary.md#g-overfitting)[Activation function (ReLU) and residual connections](glossary.md#g-activation)[Training, validation and test data](glossary.md#g-split)[Drift](glossary.md#g-drift)[Precision and recall](glossary.md#g-precrec)[Label (outcome)](glossary.md#g-label)[Likelihood, MLE and MAP](glossary.md#g-likelihood)[Regularisation](glossary.md#g-regularisation)[t-SNE, ICA, Gaussian mixtures and LDA](glossary.md#g-unsup)

Before the [boosted trees](glossary.md#g-trees "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.") won the bake-off, [Bernoulli](glossary.md#g-distributions "Standard shapes for randomness. Gaussian (normal): the bell curve, for measurements. Poisson: for counts of events. Bernoulli: for yes/no outcomes.")'s actuaries showed us their own toolbox: regression models priced claim severity, a [nearest-neighbour](glossary.md#g-ann "Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast.") lookup found "claims like this one", a linear SVM sorted adjuster notes, and PCA shrank our 1,024-dimension [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") before anyone paid for a bigger [vector database](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast."). These tools are old. That's why they're still asked about.

![Plato's cave](../art/classical.svg)

> **The muse: Plato's cave.** In Plato's *Republic*, prisoners chained in a cave see only shadows of objects cast on the wall by a fire, and mistake them for reality. A shadow is a projection: it loses a dimension. But some walls throw a much more faithful shadow than others. Side-on, a cube looks like a square. At the right angle, its depth shows.
>
> **The bridge.** PCA chooses the wall. Among all the ways to project high-dimensional data into fewer dimensions, it picks the directions where the shadow is widest, where the most variance survives. Like the prisoners, remember it's still a shadow: the projection can hide exactly the detail you needed.

### Regression techniques

> **💡 In plain words**
>
> Regression means fitting a formula that predicts a number. The three formulas differ in how they treat the [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") (β) they learn.
>
> **OLS** (ordinary least squares) finds the weights that make the squared errors as small as possible: the classic line of best fit. **[Ridge](glossary.md#g-lr "Logistic regression is the classic simple model for yes/no outcomes. Ridge (L2) and lasso (L1) are versions that penalise large weights to avoid overfitting; lasso can switch unhelpful features off entirely. Huber is a version that isn't thrown by extreme values.")** adds a penalty (λ) that keeps all weights modest, which stops the fit going wild when inputs are similar to each other. **Lasso** uses a different penalty that pushes some weights all the way to zero, effectively deleting unhelpful inputs.
>
> The table is a menu: which technique to use for which job. The notable rows: logistic regression is, despite its name, for yes/no questions. GLMs handle counts and amounts that can't go negative and have a long tail of big values. Huber and quantile regression cope with extreme values, or predict a high [percentile](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.") (such as "the loss we'd exceed only 1 day in 20") rather than the average.

    OLS: β̂ = (XᵀX)⁻¹Xᵀy   Ridge: β̂ = (XᵀX + λI)⁻¹Xᵀy   Lasso: min ‖y − Xβ‖² + λ‖β‖₁

*Ridge shrinks every coefficient (stable with correlated [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.")). Lasso sets some exactly to zero (built-in feature selection). Elastic net mixes the two.*

| Technique                                                                                                                                                                                                                                        | Use it when                                                                                                                                                                                                                                                         |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Linear (OLS), polynomial                                                                                                                                                                                                                         | A baseline with interpretable coefficients; polynomial terms for curvature                                                                                                                                                                                          |
| Ridge, Lasso, Elastic net                                                                                                                                                                                                                        | Many or correlated features; you want stability (L2) or sparsity (L1)                                                                                                                                                                                               |
| Logistic regression                                                                                                                                                                                                                              | Despite the name, classification: models log-odds (Chapter 3)                                                                                                                                                                                                       |
| GLMs: Poisson, Gamma, Tweedie                                                                                                                                                                                                                    | Counts and skewed positive amounts: g(E\[y\]) = Xβ with a log link. The insurance pricing standard (claim frequency × severity).                                                                                                                                    |
| Robust (Huber), quantile                                                                                                                                                                                                                         | [Outliers](glossary.md#g-outliers "Outliers are values far from the rest. A z-score measures how many standard deviations from average a value is; the IQR rule flags values well outside the middle half of the data."), or when you need P90 rather than the mean |
| Tree ensembles, SVR, KNN, [neural](glossary.md#g-neural "A model made of many layers of simple calculations, loosely inspired by the brain. Each layer transforms its inputs a little, and together they can learn very complex patterns.") nets | Non-linear effects and interactions at the cost of interpretability                                                                                                                                                                                                 |

### SVM: the widest street

> **💡 In plain words**
>
> Imagine two groups of points on a map and you have to draw a road that separates them. An **SVM** (support vector machine) draws the **widest possible road** with each group kept to its own side. The points on the road's edges, the "support vectors", are the only ones that decide where it goes.
>
> The formula balances two wishes: a wide road (small ‖w‖) and few points on the wrong side or inside the road (the penalty, scaled by C). A large C insists on separating everything; a small C accepts a few exceptions for a wider, more general road.
>
> The **kernel trick** lets the road curve. Instead of separating points as they are, the SVM behaves as if they'd been moved into a richer space where a straight road works, without ever doing that move explicitly. SVMs are excellent for text classification, but slow on millions of records and don't give reliable probabilities.

    min ½‖w‖² + C Σ max(0, 1 − yᵢ(w·xᵢ + b))

*Maximise the margin 2/‖w‖ between classes, with a hinge-loss penalty for points inside it. Only the points on the margin (support vectors) define the boundary.*

The **kernel trick** replaces [dot products](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated.") with K(x, x′) = φ(x)·φ(x′), for example the RBF kernel exp(−γ‖x − x′‖²), giving a curved boundary without ever computing φ. Strengths: excellent on high-dimensional sparse data (a [TF-IDF](glossary.md#g-tfidf "An old, simple way to score how important a word is to a document: frequent in this document, rare across all documents.") text classifier is still a strong baseline). Weaknesses: kernel SVMs scale roughly quadratically or worse with n, need feature scaling, and don't output [calibrated](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") probabilities.

### KNN: you are the company you keep

> **💡 In plain words**
>
> **KNN** (k-nearest neighbours) predicts by asking: "which k past cases are most like this one, and what happened to them?". If most of the 5 most similar past claims were problems, this one probably is too.
>
> There's no training at all; all the work happens at prediction time, comparing the new case with every stored one. That's why it needs a fast lookup structure (the same idea as a vector database) once the data is large.
>
> The choice of k is the [bias](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.")–variance trade-off again: k = 1 copies the single nearest case, quirks and all; k = 500 smooths everything into the average. Two cautions: inputs must be on comparable scales, or one big number dominates the "distance"; and with very many inputs, everything starts to look equally far away, so "nearest" stops meaning much. Don't confuse it with k-means, which groups unlabelled data.

    ŷ(x) = majority (or mean) of y over the k nearest neighbours of x

*No training at all: a "lazy" learner. Small k gives low bias and high variance. Large k gives the opposite: Chapter 2 again.*

Strengths: simple, no assumptions, naturally multi-class. Weaknesses: each prediction is O(n·d) unless you use an index (which is exactly what vector databases are, Chapter 16), it needs [scaled features](glossary.md#g-preprocessing "Preparing data before modelling. Scaling or standardising puts numbers on comparable scales; encoding turns categories (like 'sector') into numbers; imputation fills in missing values sensibly."), and it suffers from the curse of dimensionality (in high dimensions, everything is nearly equidistant). Don't confuse KNN with k-means: KNN is [supervised](glossary.md#g-supervised "Supervised learning learns from past examples where the right answer is known. Unsupervised learning looks for structure, such as groups or oddities, when no answers are recorded.") prediction, k-means is unsupervised [clustering](glossary.md#g-clustering "Clustering groups similar cases together without being told the groups. Anomaly detection finds cases that don't fit any normal pattern.").

### PCA: the most informative shadow

> **💡 In plain words**
>
> Hold a 3-D object up to a lamp: its [shadow](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") on the wall is 2-D. Some angles give a shadow that shows the shape clearly; others give a meaningless blob. **PCA** finds the most informative angle for data with many columns, then keeps just a few "shadow" dimensions.
>
> The formulas say how: compute how every pair of columns varies together (the [covariance](glossary.md#g-covariance "Variance measures how spread out a quantity is. Covariance measures whether two quantities move together. Eigenvectors of the covariance matrix are the main directions in which the data spreads, which is what PCA finds.") matrix Σ), then find its main directions (eigenvectors). Each direction comes with a number (eigenvalue) saying how much of the data's spread it captures. Keep the top few and you keep most of the information in far fewer numbers.
>
> Uses: shrinking embeddings so they're cheaper to store (here, 384 numbers down to 20 while keeping 95% of the spread), drawing complex data on a 2-D chart, and removing noise. Cautions: it only finds straight-line structure, it's thrown by inputs on different scales, and the direction it drops for being "small" could be the one that predicts what you care about.

    Σ = XᵀX / (n − 1) (X centred),   Σvᵢ = λᵢvᵢ,   explained variance = λᵢ / Σⱼ λⱼ

*The principal components are the eigenvectors of the covariance matrix, ordered by eigenvalue. Equivalently X = UΣVᵀ (SVD), components are the rows of Vᵀ. Project onto the top k to keep most of the variance in k dimensions.*

> 🎛️ **Interactive figure:** Correlate two rating factors and watch one principal component take over. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#classical).

**Practical applications:** compressing embeddings (384 → 20 dimensions below, with 95% of the variance kept), visualising high-dimensional data, denoising, de-correlating features before regression, and speeding up KNN. **Caveats:** PCA is linear, scale-sensitive (standardise first), its components are hard to interpret, and it's unsupervised, so it can discard a low-variance direction that happens to be the most predictive one.

### The code

```python
# The classical toolkit: regression family, SVM vs KNN, and PCA, all on claims-like data
import numpy as np
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Lasso, LinearRegression, PoissonRegressor, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

rng = np.random.default_rng(27)
# 1. REGRESSION: claim severity. Skewed, positive, a few huge losses.
n = 4_000
X = rng.normal(size=(n, 8))
y = np.exp(7 + 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * X[:, 2] * X[:, 3] + rng.normal(0, 0.4, n))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
models = {"OLS": LinearRegression(), "Ridge (L2)": Ridge(alpha=1.0), "Lasso (L1)": Lasso(alpha=50),
          "Huber (robust)": HuberRegressor(max_iter=500),
          "Poisson GLM, log link": PoissonRegressor(alpha=1e-4, max_iter=1000),
          "Gradient boosting": HistGradientBoostingRegressor(random_state=0)}
for name, m in models.items():
    m = make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
    print(f"{name:<22} MAE £{mean_absolute_error(y_te, m.predict(X_te)):,.0f}")

# 2. SVM vs KNN on a curved boundary (scale first: both are distance/geometry based)
Xm, ym = make_moons(1_000, noise=0.25, random_state=0)
Xa, Xb, ya, yb = train_test_split(Xm, ym, random_state=0)
for name, m in [("linear SVM", SVC(kernel="linear")), ("RBF SVM (kernel trick)", SVC(kernel="rbf", C=1)),
                ("KNN k=1 (memorises)", KNeighborsClassifier(1)), ("KNN k=15", KNeighborsClassifier(15))]:
    m = make_pipeline(StandardScaler(), m).fit(Xa, ya)
    print(f"{name:<24} train {m.score(Xa, ya):.2f}  test {m.score(Xb, yb):.2f}")

# 3. PCA: 384-d "embeddings" that secretly live near a 20-d subspace
Z = rng.normal(size=(2_000, 20)) @ rng.normal(size=(20, 384)) + 0.3 * rng.normal(size=(2_000, 384))
pca = PCA().fit(Z)
k95 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95)) + 1
print(f"PCA: {k95} of 384 components keep 95% of the variance -> {384 / k95:.0f}x smaller vectors")
```

📄 [`code/04-classical/c27_classical.py`](../code/04-classical/c27_classical.py). Output when run:

    OLS                    MAE £595
    Ridge (L2)             MAE £595
    Lasso (L1)             MAE £584
    Huber (robust)         MAE £559
    Poisson GLM, log link  MAE £507
    Gradient boosting      MAE £511
    linear SVM               train 0.86  test 0.83
    RBF SVM (kernel trick)   train 0.94  test 0.94
    KNN k=1 (memorises)      train 1.00  test 0.93
    KNN k=15                 train 0.94  test 0.92
    PCA: 19 of 384 components keep 95% of the variance -> 20x smaller vectors

### ⚖️ The trade-off card

**Why this**

Established statistical methods are fast, explainable and often good enough, and they're what the claims director and regulators already trust.

**Where it breaks**

- Simple straight-line models fit badly when a few very large amounts dominate.
- Some methods give nonsense if the inputs aren't put on comparable scales first.
- Some methods become far too slow on millions of records.
- Shrinking the data can throw away exactly the information that predicts the outcome.

**How you'd know it's getting worse**

- Errors are reviewed by segment, not just overall.
- Results are re-checked when settings change.
- After shrinking the data, check that the final results haven't got worse.

#### ⚙️ The technical version, for the interview

**Why this**

Classical models are fast, explainable baselines and often good enough. A Poisson or Gamma GLM is what actuaries and regulators already trust for severity. PCA is the cheapest way to cut vector storage.

**Where it breaks**

- OLS on skewed money targets.
- Unscaled features in SVM, KNN or PCA.
- Kernel SVMs on millions of rows.
- KNN in high dimensions without an index.
- PCA throwing away the predictive signal.

**How you'd know it's getting worse**

- [Residual](glossary.md#g-activation "An activation function adds a bend (non-linearity) after each layer so the network can learn curved, complex patterns; ReLU is the most common. Residual connections let information skip past layers, which makes very deep networks trainable.") plots by segment.
- [Validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") curves over C, γ and k.
- Explained-variance [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") when the PCA is refitted on new data.
- Downstream [recall](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.") after compression.

### 🎤 Say it in the room

> "PCA finds orthogonal directions of maximum variance, the eigenvectors of the covariance matrix, and projects data onto the top few, so you keep most of the information in fewer dimensions. I use it to compress embeddings, visualise, denoise and de-correlate features. Its limits: linear, scale-sensitive, unsupervised. For regression I choose by target and goal: OLS as a baseline, ridge or lasso for correlated or many features, GLMs with a log link for counts and skewed amounts like claim severity, Huber or quantile for outliers and percentiles, trees for interactions. SVM maximises the margin with a hinge loss, and kernels give curved boundaries. It's great for high-dimensional text, but scales poorly and isn't calibrated. KNN predicts from the nearest [labelled](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") neighbours, with no training but costly lookups, needs scaling, and suffers in high dimensions. k trades bias for variance."

### Follow-ups they'll ask

[MLE](glossary.md#g-likelihood "Likelihood measures how probable the observed data is under a model. Maximum likelihood (MLE) picks the settings that make the data most probable. MAP does the same but also includes a prior belief about sensible settings.") versus MAP?  
MLE maximises the likelihood. MAP adds a prior. L2 [regularisation](glossary.md#g-regularisation "Deliberately limiting how complicated a model can become, so it learns general patterns rather than noise.") is MAP with a Gaussian prior on the weights, and L1 is a Laplace prior.

K-means versus KNN?  
K-means: unsupervised, finds k cluster centres. KNN: supervised, predicts from k labelled neighbours. They share only the letter k and a distance metric.

PCA versus [t-SNE](glossary.md#g-unsup "More classical techniques. t-SNE draws high-dimensional data as a 2-D picture. ICA separates mixed signals. Gaussian mixture models find overlapping groups. LDA (linear discriminant analysis) finds the direction that best separates labelled groups.") or UMAP?  
PCA is linear, deterministic and good for compression. t-SNE and UMAP are non-linear and good for 2-D pictures of clusters, but distances between clusters aren't meaningful.

---
[← Chapter 3](03-loss.md) · [Contents](../README.md#chapters) · [Chapter 5 →](05-trees.md)
