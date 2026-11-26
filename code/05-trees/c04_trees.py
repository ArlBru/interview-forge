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
