# Finale: the training loop you describe in the project walkthrough
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

rng = np.random.default_rng(12)
n = 60_000
df = pd.DataFrame({
    "reported_at": pd.date_range("2023-01-01", periods=n, freq="15min"),
    "amount": rng.lognormal(8, 1, n),
    "days_to_report": rng.exponential(20, n),
    "prior_claims": rng.poisson(1, n),
})
logit = -5.5 + 0.0004 * df.days_to_report ** 2 + 0.5 * df.prior_claims
df["suspicious"] = rng.random(n) < 1 / (1 + np.exp(-logit))

# Time-based split: train on the past, validate on the next month, test on the one after
cut1, cut2 = df.reported_at.quantile([0.7, 0.85])
tr, va, te = df[df.reported_at < cut1], df[df.reported_at.between(cut1, cut2)], df[df.reported_at > cut2]
feats = ["amount", "days_to_report", "prior_claims"]

model = lgb.LGBMClassifier(n_estimators=2_000, learning_rate=0.03, num_leaves=31,
                           scale_pos_weight=(~tr.suspicious).sum() / tr.suspicious.sum(),
                           random_state=0, verbose=-1)
model.fit(tr[feats], tr.suspicious, eval_set=[(va[feats], va.suspicious)],
          eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
s = model.predict_proba(te[feats])[:, 1]

# The business metric: adjusters can review 200 claims a month. How many are real?
k = 200
top = np.argsort(-s)[:k]
print(f"base rate {te.suspicious.mean():.3%}   PR-AUC {average_precision_score(te.suspicious, s):.3f}")
print(f"precision@{k}: {te.suspicious.values[top].mean():.2%}  (random review: {te.suspicious.mean():.2%})")
