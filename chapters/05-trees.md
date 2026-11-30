[← Chapter 4](04-classical.md) · [Contents](../README.md#chapters) · [Chapter 6 →](06-imbalance.md)

# Chapter 5 · Three forests walk into a claims table

*Asked in: AI Eng · Round 1 · Q4 · Apple · R1 · Q4*

> How do Random Forest, XGBoost, and LightGBM differ? When would you choose one over the others?

> How do you approach feature selection and model optimization for large datasets?

> **📁 The case file · Chapter 5** · claims stage: **Triage**
>
> **The business problem:** The team must choose the main model that will score every new claim.
>
> **What this chapter builds:** A side-by-side comparison of the three leading methods for spreadsheet-style data, and an explanation of which claim details drive the scores.
>
> **Goes in → comes out:** The claims table → a model that ranks every new claim by how likely it is to involve overpayment or fraud
>
> **Why it matters to Bernoulli Re:** This model is the heart of the system: it decides which claims people look at.
>
> **Next:** Chapter 6: measuring it fairly.
>
> **My update for the tech lead, in plain language:** *I compared the three standard methods for this kind of table data and picked the one that scored best on later data, not just training data. I chose it over a neural network because it's more accurate on this sort of data and much cheaper to run. The main risk is that it gets out of date, so it needs regular retraining.*

Claims data is tabular: amounts, dates, perils, counts. On tabular data, tree ensembles still beat deep learning more often than not. So we held a bake-off, and the interesting part wasn't who won. It was *why* each one behaves as it does.

![Galton's ox and Michelangelo's marble](../art/trees.svg)

> **The muse: Galton's ox and Michelangelo's marble.** In 1906, at a country fair in Plymouth, Francis Galton collected 787 guesses of an ox's dressed weight. No single farmer was reliable, but the crowd's middle guess landed within about 1% of the true 1,198 lb. That's a **random forest**: many noisy, independent judges whose errors cancel out. Michelangelo described sculpture as freeing the figure already inside the stone, one chip at a time. That's **boosting**: each new tree removes a little of what is still wrong.
>
> **The bridge.** Bagging needs *independent* judges, which is why random forests decorrelate their trees. Boosting needs a *careful* sculptor, which is why it uses a small learning rate. Chip too greedily and you crack the marble, which is overfitting.

### The maths

**Random forest (Breiman, 2001)** is bagging. It grows many deep trees on bootstrap samples, each split considering a random subset of features, then averages them. The averaging is pure variance reduction. For B trees with variance σ² and pairwise correlation ρ:

    Var(average) = ρσ² + (1 − ρ)σ² / B

*More trees kill the second term. Random feature subsets lower ρ, which shrinks the first.*

**Gradient boosting** adds shallow trees one after another, each fitted to the current errors: F_(m)(x) = F_(m−1)(x) + η f_(m)(x). That reduces bias. **XGBoost (Chen & Guestrin, 2016)** uses a second-order Taylor expansion of the loss, with gradients gᵢ and Hessians hᵢ, plus explicit regularisation:

    Obj ≈ Σ [gᵢ f(xᵢ) + ½ hᵢ f(xᵢ)²] + γT + ½λ Σ wⱼ²   ⇒   wⱼ* = −Gⱼ / (Hⱼ + λ)
     Gain = ½ [GL²/(HL+λ) + GR²/(HR+λ) − (GL+GR)²/(HL+HR+λ)] − γ

*A split is kept only if it pays for its complexity, γ.*

**LightGBM (Ke et al., Microsoft, 2017)** optimises the same kind of objective, but engineered for speed. It buckets features into histograms, grows trees *leaf-wise* (always splitting the leaf with the biggest gain, where XGBoost defaults to level by level), samples rows by gradient size (GOSS: keep the large-gradient rows, sample the small ones), and bundles mutually exclusive sparse features (EFB).

|                | Random forest                                                            | XGBoost                                                                   | LightGBM                                                              |
|----------------|--------------------------------------------------------------------------|---------------------------------------------------------------------------|-----------------------------------------------------------------------|
| Ensembling     | Bagging, parallel                                                        | Boosting, sequential                                                      | Boosting, sequential                                                  |
| Mainly reduces | Variance                                                                 | Bias                                                                      | Bias                                                                  |
| Tree growth    | Deep, unpruned                                                           | Level-wise (default)                                                      | Leaf-wise                                                             |
| Tuning effort  | Low                                                                      | Medium                                                                    | Medium, watch num_leaves                                              |
| Speed at scale | Slow on large data                                                       | Fast with hist                                                            | Usually fastest                                                       |
| Pick it when   | You want a robust baseline with little tuning and an out-of-bag estimate | You want a mature all-rounder with monotonic constraints and wide tooling | The data is large and wide and you need speed. Careful on small data. |

### The code: the bake-off

```python
# Chapter 4: three tree ensembles, one imbalanced claims-like dataset
import time
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb

X, y = make_classification(n_samples=100_000, n_features=30, n_informative=10,
                           weights=[0.97], flip_y=0.01, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           n_jobs=-1, random_state=0),
    "XGBoost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                                 reg_lambda=1.0, tree_method="hist", random_state=0),
    "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                   min_child_samples=50, random_state=0, verbose=-1),
}
for name, m in models.items():
    t = time.perf_counter(); m.fit(X_tr, y_tr); secs = time.perf_counter() - t
    ap = average_precision_score(y_te, m.predict_proba(X_te)[:, 1])
    print(f"{name:>12}: PR-AUC {ap:.3f}   fit {secs:5.1f}s")

# XGBoost's optimal leaf weight, by hand: w* = -G / (H + lambda)
import numpy as np
p, y_leaf = np.array([0.2, 0.3, 0.6]), np.array([1, 0, 1])
G, H = np.sum(p - y_leaf), np.sum(p * (1 - p))     # log-loss gradients and hessians
print(f"leaf weight w* = {-G / (H + 1.0):.3f}  (added to the log-odds of these rows)")
```

📄 [`code/05-trees/c04_trees.py`](../code/05-trees/c04_trees.py). Output when run:

    RandomForest: PR-AUC 0.773   fit 116.2s
         XGBoost: PR-AUC 0.805   fit   3.1s
        LightGBM: PR-AUC 0.813   fit   3.8s
    leaf weight w* = 0.559  (added to the log-odds of these rows)

100,000 synthetic rows with 3% positives, on a two-core machine. Your numbers will differ. The pattern is the point: boosting beat bagging on PR-AUC, and was far faster here.

### Feature selection and model optimisation on large datasets

- **Filter** (fast, model-free, on a sample): mutual information, correlation, missing-rate and variance screens. Drop leaky features first.
- **Embedded:** L1 penalties, tree importance. But impurity importance favours high-cardinality features, so confirm with **permutation importance on held-out data** or SHAP.
- **Wrapper** (expensive): recursive feature elimination. Use it on a shortlist only.
- **Hyperparameters:** random search beats grid search. Bayesian optimisation (Optuna) and successive halving or Hyperband give many configurations little data and promote the survivors. Always use early stopping.
- **Scale:** tune on a stratified sample, train the final model on everything; LightGBM or XGBoost with histogram binning, distributed if needed. Cache feature matrices in Parquet.

```python
# Feature selection and hyperparameter search that scale
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import HalvingRandomSearchCV, train_test_split

X, y = make_classification(n_samples=40_000, n_features=40, n_informative=6, n_redundant=4,
                           weights=[0.9], random_state=37)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, stratify=y, random_state=0)

# Filter (cheap, model-free) on a sample: mutual information
idx = np.random.default_rng(0).choice(len(X_tr), 5_000, replace=False)
mi = mutual_info_classif(X_tr[idx], y_tr[idx], random_state=0)
print("top-8 by mutual information:", np.argsort(-mi)[:8].tolist())

# Embedded + permutation importance on HELD-OUT data (impurity importance is biased)
m = HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)
pi = permutation_importance(m, X_va, y_va, scoring="average_precision", n_repeats=3, random_state=0)
keep = np.where(pi.importances_mean > 0.002)[0]
print(f"permutation importance keeps {len(keep)} of 40 features:", keep.tolist())

# Successive halving: many configs on little data, the survivors get more
search = HalvingRandomSearchCV(HistGradientBoostingClassifier(random_state=0),
    {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [15, 31, 63], "l2_regularization": [0, 1, 10]},
    resource="n_samples", min_resources=2_000, factor=3, scoring="average_precision", random_state=0)
search.fit(X_tr[:, keep], y_tr)
print("halving search:", search.n_candidates_, "candidates per round ->", search.best_params_)
```

📄 [`code/05-trees/c37_feature_selection.py`](../code/05-trees/c37_feature_selection.py). Output when run:

    top-8 by mutual information: [26, 2, 0, 30, 14, 35, 31, 18]
    permutation importance keeps 10 of 40 features: [0, 2, 11, 14, 18, 25, 26, 30, 31, 35]
    halving search: [15, 5, 2] candidates per round -> {'max_leaf_nodes': 31, 'learning_rate': 0.3, 'l2_regularization': 10}

### ⚖️ The trade-off card

**Why this**

For tables of numbers like ours, this family of methods gives the best accuracy for the effort. I start with the simpler version as a baseline and use the stronger one in production.

**Where it breaks**

- On small datasets it can memorise, so its complexity must be capped.
- It can't predict values outside the range it has seen before.
- It can chase mistakes in the historical records.
- Text and images need different models.

**How you'd know it's getting worse**

- Training settles at very different points from one retrain to the next.
- The list of factors that drive the scores reshuffles.
- Results on next month's data fall further behind results in testing.

#### ⚙️ The technical version, for the interview

**Why this**

On tabular claims data, boosted trees give the best accuracy per hour of effort. I start with a random forest baseline and ship LightGBM or XGBoost.

**Where it breaks**

- Leaf-wise growth overfits small data, so cap num_leaves and raise min_child_samples.
- Trees can't extrapolate beyond the training range.
- Boosting chases label noise.
- Raw text and images need other models.
- High-cardinality categoricals: consider CatBoost.

**How you'd know it's getting worse**

- The early-stopping round shifts sharply between retrains.
- Feature importance or SHAP rankings reshuffle.
- The gap between validation PR-AUC and next month's PR-AUC widens.

### 🎤 Say it in the room

> "Random forest is bagging. It averages many deep, decorrelated trees, so it cuts variance, needs little tuning and is hard to break. XGBoost and LightGBM are gradient boosting. They add shallow trees sequentially to fix the residual errors, so they cut bias. XGBoost uses a second-order expansion with explicit L2 and complexity penalties, so a leaf weight is minus G over H plus lambda. LightGBM adds histogram binning, leaf-wise growth, gradient-based sampling and feature bundling, which makes it the fastest on big, wide data. Leaf-wise growth overfits small data, though. So: forest for a quick robust baseline, XGBoost as the safe all-rounder with good constraints, LightGBM when data is big and speed matters. And I'd decide with a proper comparison, not by reputation."

### Follow-ups they'll ask

Why does boosting need a learning rate?  
Shrinkage. Small η means each tree corrects only part of the error, so you need more trees but get better generalisation. Pair it with early stopping.

Can a random forest overfit?  
Adding trees doesn't overfit. Fully deep trees on noisy data can, so use min_samples_leaf and max_features.

How do you handle imbalance in these libraries?  
scale_pos_weight or class weights, evaluated with PR-AUC (Chapter 6) and an adjusted decision threshold.

---
[← Chapter 4](04-classical.md) · [Contents](../README.md#chapters) · [Chapter 6 →](06-imbalance.md)
