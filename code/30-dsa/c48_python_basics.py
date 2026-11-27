# Python & data essentials: containers, NumPy vs pandas, and cleaning a claims extract
import time
import numpy as np
import pandas as pd

# 1. Containers: pick by mutability, ordering, uniqueness and lookup cost
perils_list = ["flood", "fire", "flood"]          # ordered, mutable, duplicates allowed, O(n) membership
claim_key = ("CLM-00042", 2026)                   # ordered, IMMUTABLE -> hashable, can be a dict key or set member
perils_set = set(perils_list)                     # unordered, unique, O(1) average membership
paid_by_claim = {claim_key: 1200.0}               # key -> value, O(1) average lookup, insertion-ordered (3.7+)
big = list(range(1_000_000)); big_set = set(big)
t = time.perf_counter(); 999_999 in big; t_list = time.perf_counter() - t
t = time.perf_counter(); 999_999 in big_set; t_set = time.perf_counter() - t
print(f"membership: list {t_list * 1e3:.2f} ms vs set {t_set * 1e6:.1f} µs | unique perils {sorted(perils_set)}")
try:
    {["mutable", "list"]: 1}
except TypeError as e:
    print("lists can't be dict keys:", e)

# 2. NumPy vs pandas: one typed block of numbers vs a labelled table of mixed columns
arr = np.array([[1200.0, 3], [560.0, 1]])         # homogeneous dtype, positional, fast vectorised maths
df = pd.DataFrame({"claim_id": ["CLM-1", "CLM-2"], "paid": [1200.0, 560.0], "peril": ["flood", "fire"]})
print("numpy dtype:", arr.dtype, "| pandas dtypes:", dict(df.dtypes.astype(str)))
print("pandas sits on numpy:", type(df["paid"].to_numpy()).__name__)

# 3. Cleaning: missing values, duplicates, outliers
raw = pd.DataFrame({
    "claim_id": ["CLM-1", "CLM-2", "CLM-2", "CLM-3", "CLM-4", "CLM-5", "CLM-6"],
    "updated": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-09", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"]),
    "paid": [1200.0, 560.0, 640.0, np.nan, 900.0, 250_000.0, 700.0],
    "days_to_report": [3, 10, 10, 7, np.nan, 2, 5]})
# duplicates: same claim re-sent by a later extract -> keep the latest version per business key
clean = raw.sort_values("updated").drop_duplicates("claim_id", keep="last")
# missing: record that it was missing (often informative), then impute with TRAINING statistics
for col in ["paid", "days_to_report"]:
    clean[col + "_missing"] = clean[col].isna()
    clean[col] = clean[col].fillna(clean[col].median())
# outliers: flag with the IQR rule. A £250k claim may be real (a large loss), so flag, don't delete
q1, q3 = clean["paid"].quantile([0.25, 0.75]); fence = q3 + 1.5 * (q3 - q1)
clean["paid_outlier"] = clean["paid"] > fence
print(clean[["claim_id", "paid", "paid_missing", "paid_outlier"]].to_string(index=False))
