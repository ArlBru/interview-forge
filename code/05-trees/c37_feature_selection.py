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
