# Chapter 1: a reproducible pipeline for millions of rows
import hashlib, json, random
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Config:
    data_version: str = "claims_2026_11_01"   # immutable snapshot, never "latest"
    seed: int = 42
    train_pct: int = 80
    model: str = "lightgbm"
    learning_rate: float = 0.05

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)    # + torch.manual_seed(seed) if used

def bucket(claim_id: str) -> int:
    """Deterministic 0-99 bucket: same id -> same split, on any machine, forever."""
    return int(hashlib.md5(claim_id.encode()).hexdigest(), 16) % 100

def split(df, cfg):
    b = df["claim_id"].map(bucket)
    return df[b < cfg.train_pct], df[b >= cfg.train_pct]

def run_id(cfg):
    """Same config -> same id. The experiment is its own fingerprint."""
    return hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:10]

cfg = Config()
seed_everything(cfg.seed)
df = pd.DataFrame({"claim_id": [f"CLM-{i:07d}" for i in range(1_000_000)]})
train, test = split(df, cfg)
print(f"run {run_id(cfg)}: train={len(train):,} test={len(test):,}")
print("stable across runs:", bucket("CLM-0000042") == bucket("CLM-0000042"))

# At real scale: stream Parquet in batches instead of loading everything
# import pyarrow.dataset as ds
# for batch in ds.dataset("s3://claims/v=2026_11_01/").to_batches(batch_size=500_000):
#     process(batch.to_pandas())
# Log cfg, run_id, data hash, git commit and metrics to MLflow / W&B on every run.
