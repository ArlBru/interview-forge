# Chapter 5: evaluating with 1% positives
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=50_000, n_features=20, weights=[0.99],
                           class_sep=0.8, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=1)

print(f"'always legit' accuracy: {accuracy_score(y_te, np.zeros_like(y_te)):.3f}  <- the trap")

clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_tr, y_tr)
scores = clf.predict_proba(X_te)[:, 1]
pred = scores >= 0.5
print(f"precision {precision_score(y_te, pred):.3f}  recall {recall_score(y_te, pred):.3f}"
      f"  F1 {f1_score(y_te, pred):.3f}")
print(f"ROC-AUC {roc_auc_score(y_te, scores):.3f}   PR-AUC {average_precision_score(y_te, scores):.3f}"
      f"   PR-AUC of a coin {y_te.mean():.3f}")

# Pick the threshold the business can afford: best recall with precision >= 0.30
prec, rec, thr = precision_recall_curve(y_te, scores)
ok = np.where(prec[:-1] >= 0.30)[0]
best = ok[np.argmax(rec[ok])]
print(f"threshold {thr[best]:.3f} -> precision {prec[best]:.3f}, recall {rec[best]:.3f}")
