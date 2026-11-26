# Accuracy dropped. Is it the data (P(x)), the world (P(y|x)), or our own pipeline?
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
rng = np.random.default_rng(24)

def batch(n, broken_channel=False):
    df = pd.DataFrame({"channel": rng.choice(["broker", "portal", "email"], n),
                       "amount": rng.lognormal(8, 1, n), "days_to_report": rng.exponential(20, n)})
    df["label"] = rng.random(n) < 1 / (1 + np.exp(-(-4 + 0.08 * df.days_to_report)))
    if broken_channel:   # an upstream release started sending HOURS for portal claims
        m = df.channel == "portal"
        df.loc[m, "days_to_report"] *= 24
    return df

predict = lambda d: (1 / (1 + np.exp(-(-4 + 0.08 * d.days_to_report)))) > 0.5
ref, cur = batch(20_000), batch(20_000, broken_channel=True)

# 1. Is the drop real? Same metric code, enough labels, labels already matured?
for name, d in [("last month", ref), ("this week", cur)]:
    print(f"{name:>10}: accuracy {np.mean(predict(d) == d.label):.3f}  n={len(d):,}")

# 2. Which inputs moved? KS test per numeric feature
for col in ["amount", "days_to_report"]:
    stat, p = ks_2samp(ref[col], cur[col])
    print(f"KS {col:>15}: D={stat:.3f}  {'DRIFT' if stat > 0.1 else 'stable'}")

# 3. Where? Slice the error by segment
seg = cur.assign(ok=predict(cur) == cur.label).groupby("channel").ok.mean()
print("accuracy by channel:", seg.round(3).to_dict())

# 4. Same feature, online vs offline: a training-serving skew check
print("median days_to_report by channel:",
      cur.groupby("channel").days_to_report.median().round(1).to_dict())
