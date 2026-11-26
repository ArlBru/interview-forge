# Python and data fluency interviewers probe: vectorise, merge safely, stream, type, test
import time
from typing import Iterator
import numpy as np
import pandas as pd

rng = np.random.default_rng(43)
claims = pd.DataFrame({"claim_id": range(200_000), "policy_id": rng.integers(0, 50_000, 200_000),
                       "paid": rng.lognormal(7, 1, 200_000)})
policies = pd.DataFrame({"policy_id": range(50_000), "region": rng.choice(["N", "S", "E", "W"], 50_000)})

t = time.perf_counter(); slow = [p * 1.2 if p > 1000 else p for p in claims.paid]; t_loop = time.perf_counter() - t
t = time.perf_counter(); fast = np.where(claims.paid > 1000, claims.paid * 1.2, claims.paid); t_vec = time.perf_counter() - t
print(f"loop {t_loop * 1e3:.0f} ms vs vectorised {t_vec * 1e3:.1f} ms  (same result: {np.allclose(slow, fast)})")

# Merges: declare the expected cardinality, or a duplicated key silently multiplies rows
merged = claims.merge(policies, on="policy_id", how="left", validate="many_to_one")
summary = merged.groupby("region", as_index=False).agg(claims=("claim_id", "size"), paid=("paid", "sum"))
print(summary.round(0).to_string(index=False))
try:
    claims.merge(pd.concat([policies, policies.head(1)]), on="policy_id", validate="many_to_one")
except pd.errors.MergeError as e:
    print("caught duplicate key:", str(e)[:48], "...")

def read_in_batches(n_rows: int, batch: int = 50_000) -> Iterator[pd.DataFrame]:
    """Generators keep memory flat: process a stream without loading it all."""
    for start in range(0, n_rows, batch):
        yield claims.iloc[start:start + batch]
print("streamed total paid matches:", np.isclose(sum(b.paid.sum() for b in read_in_batches(len(claims))), claims.paid.sum()))
