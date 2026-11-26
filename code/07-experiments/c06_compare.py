# Chapter 6: is model B really better than model A?
import numpy as np
from scipy import stats
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

X, y = make_classification(n_samples=8_000, n_features=25, n_informative=8,
                           weights=[0.95], random_state=3)
A = lambda: LogisticRegression(max_iter=2000)
B = lambda: HistGradientBoostingClassifier(random_state=0)

# Paired: both models see exactly the same folds
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
diffs = []
for tr, te in cv.split(X, y):
    a = average_precision_score(y[te], A().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
    b = average_precision_score(y[te], B().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
    diffs.append(b - a)
d = np.array(diffs); k = len(d)

# Nadeau-Bengio corrected t-test: folds overlap, so inflate the variance
n_te, n_tr = len(y) / 5, len(y) * 4 / 5
t = d.mean() / np.sqrt((1 / k + n_te / n_tr) * d.var(ddof=1))
p = 2 * stats.t.sf(abs(t), df=k - 1)
lo, hi = np.percentile(np.random.default_rng(0).choice(d, (10_000, k)).mean(1), [2.5, 97.5])
print(f"mean PR-AUC gain {d.mean():+.3f}   bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]")
print(f"corrected t = {t:.2f}, p = {p:.4f}")

# McNemar on one shared test set: only the disagreements matter
b_, c_ = 41, 19     # A right & B wrong, A wrong & B right
chi2 = (abs(b_ - c_) - 1) ** 2 / (b_ + c_)
print(f"McNemar chi2 = {chi2:.2f}, p = {stats.chi2.sf(chi2, df=1):.4f}")
