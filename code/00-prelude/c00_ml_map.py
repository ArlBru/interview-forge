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
