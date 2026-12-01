[← Prelude](00-prelude.md) · [Contents](../README.md#chapters) · [Chapter 2 →](02-bias.md)

# Chapter 1 · Same notebook, two analysts, two different answers

*Asked in: AI Eng · Round 2 · Q3 · Core-18 · Q6 · Core-18 · Q7 · Core-18 · Q17*

> Given a [dataset](glossary.md#g-dataset "A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards.") containing millions of records, how would you build an ML training and evaluation pipeline that supports experimentation and reproducibility?

> Why do we split data into training, [validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") and test sets? What is [data leakage](glossary.md#g-leakage "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life."), and how can it affect model performance? How would you version datasets, models and experiments?

> **📁 The case file · Chapter 1** · claims stage: **Notify**
>
> **The business problem:** Two analysts ran the same analysis on the same claims data and got different answers, so nobody could trust either result.
>
> **What this chapter builds:** A controlled data process: each dataset is saved as a fixed, dated copy; claims are split into "learn from" and "test on" groups so that the same customer never appears in both; and only information that was known at the time each claim was reported is used.
>
> **Goes in → comes out:** Raw claims, policy and payment records → one trusted, repeatable dataset
>
> **Why it matters to Bernoulli Re:** Results can be repeated and audited, and the model is not accidentally given hindsight it won't have in real life.
>
> **Next:** Chapter 2: the first model.
>
> **My update for the tech lead, in plain language:** *I've fixed the data so every result can be reproduced: each dataset is saved as a dated copy, and the customer is kept on one side of the train/test split only. I chose this over working from the live database because the live data changes overnight and made our two earlier results disagree. The cost is extra storage, so I need a decision on how long we keep old copies.*

New words in this chapter, explained in the glossary:[Dataset and snapshot](glossary.md#g-dataset)[Training, validation and test data](glossary.md#g-split)[Data leakage](glossary.md#g-leakage)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Hashing](glossary.md#g-hashing)[Feature](glossary.md#g-feature)[Context engineering and harness](glossary.md#g-contexteng)[Kafka, change-data-capture and Parquet](glossary.md#g-streaming)[Batching](glossary.md#g-batching)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[Deployment, container and Docker](glossary.md#g-deploy)[Attention heads, layers and parameters](glossary.md#g-multihead)[Monitoring and alerts](glossary.md#g-monitoring)[GPU and CPU](glossary.md#g-gpu)[SVM, KNN, naive Bayes and kernels](glossary.md#g-svmknn)[CI/CD, tests and regression suites](glossary.md#g-cicd)[Decision trees, random forests and gradient boosting](glossary.md#g-trees)[Learning rate, epoch, optimiser (SGD, Adam)](glossary.md#g-optimiser)[Stratified sampling and splits](glossary.md#g-stratified)[Encoder, vision encoder and projector](glossary.md#g-encoders)[Cross-validation](glossary.md#g-crossval)[Prompt and prompt engineering](glossary.md#g-prompt)

In week one, two analysts ran "the same" notebook and got [ROC-AUCs](glossary.md#g-auc "Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare.") of 0.81 and 0.77. The culprits were boring, as they always are. One query read a table called `claims_latest` that had been reloaded overnight. One `df.sample()` had no seed. And one split was random, so claims from the same policyholder sat on both sides of it. Nothing was wrong with either model. The *pipeline* wasn't reproducible, so neither number meant anything.

![Heraclitus and the river](../art/pipeline.svg)

> **The muse: Heraclitus and the river.** Heraclitus taught that everything flows: you can't step into the same river twice, because new water is always arriving. A table called `claims_latest` is that river. Every night new water arrives, and yesterday's experiment can never be stepped into again.
>
> **The bridge.** Don't fight the flow. Freeze it. A versioned snapshot is a photograph of the river at one instant, with a hash as its signature. Reproducibility means always naming which photograph you trained on.

### The maths: make every random choice a function

> **💡 In plain words**
>
> "Reproducible" means: run the same thing twice and get the same answer. That only happens if **every ingredient is pinned down**: the exact data version, the exact code, the settings, the random seed (the starting number that controls "random" choices) and the software environment. The formula simply says the result depends on those five things and nothing else.
>
> The split rule is the clever part. Instead of shuffling records randomly, each record's ID is fed through a [hash](glossary.md#g-hashing "A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets.") function, which turns it into a number between 0 and 99. Below 80 goes to training, otherwise to testing. The same ID always gives the same number, so the same customer lands on the same side on every computer, forever.
>
> Two warnings follow. Hash the right ID: if one customer has many records, they must all land on the same side. And when you're predicting the future, split by time instead, leaving a gap between the training period and the test period so nothing overlaps.

Reproducibility means each run is a pure function of its inputs: `result = f(data version, code version, config, seed, environment)`. Change one, and you know what changed. The split is the classic place this goes wrong, so make it deterministic by hashing a stable ID:

    split(id) = train if H(id) mod 100 < 80 else test

*The same claim lands in the same split on every machine, forever, and new claims don't reshuffle old ones.*

Hash on the right key. If one policyholder has many claims, hash the *policyholder* ID (a group split), or the model learns the person rather than the pattern. If you're predicting the future, split by time instead: train on the past, validate on the next period, test on the one after that.

### The pipeline, stage by stage

> **💡 In plain words**
>
> Each bullet is one habit that makes data work trustworthy. In plain terms:
>
> **Versioned data:** save dated copies and never work from a table that changes underneath you. **Scalable processing:** use file formats and tools built for big tables, and practise on a small sample before running everything. **Point-in-time [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features."):** only use what was known on the day. **Config as code:** write all settings in one file rather than changing them by hand, so a run can be repeated exactly. **Experiment tracking:** automatically record every run's settings and results, because a result nobody can find didn't happen. **A frozen evaluation [harness](glossary.md#g-contexteng "Context engineering is deciding exactly what goes into the AI's input at each step: instructions, retrieved documents, tool results, memory. The harness is all the surrounding code that manages this, plus tools, permissions, retries and logging."):** everyone tests against the same locked test set with the same scoring code, and the test set is used sparingly so it stays honest.
>
> Rosa's version: dated photos of the sales book, one recipe card everyone follows, and a tasting panel that never changes.

- **Versioned data.** Immutable snapshots (Delta [Lake](glossary.md#g-streaming "Data plumbing. Change-data-capture copies every change from a live database as it happens. Kafka is a system for streaming such events between systems. Parquet is an efficient file format for storing large tables for analysis, often in a 'data lake'."), Iceberg, DVC, or dated Parquet partitions). Never "latest". Log a hash of the snapshot with every run.
- **Scalable processing.** Columnar Parquet, Spark or Polars for feature builds, and streaming [batches](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") into training instead of loading everything into memory. Iterate on a fixed 5% sample, then run on the full data.
- **Point-in-time features.** Each feature is computed with only the data available at the claim's timestamp. Most "too good to be true" models are leaking the future.
- **Config as code.** One typed config (Hydra, [Pydantic](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict."), a dataclass). Seeds set everywhere. The environment pinned with a lockfile and a [container](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.") image.
- **Experiment tracking.** MLflow or [Weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") & Biases logs parameters, metrics, artefacts, git SHA and data hash. A run you can't find didn't happen.
- **A frozen evaluation harness.** One test set and one metric module that everybody imports. Touch the test set once per decision, not once per idea.
- **Orchestration and registry.** Airflow, Dagster or Kubeflow runs the steps. A model registry records which run became which deployed model.

### The code

```python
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
```

📄 [`code/01-pipeline/c01_pipeline.py`](../code/01-pipeline/c01_pipeline.py). Output when run:

    run c1a13df49b: train=799,857 test=200,143
    stable across runs: True

### ⚖️ The trade-off card

**Why this**

Saving fixed, dated copies of the data and splitting it by a stable rule makes any result reproducible months later, at very little cost.

**Where it breaks**

- Some computer hardware gives slightly different results on each run, so report an average over a few runs.
- Splitting by the wrong rule lets the same customer appear on both sides of the test.
- Saved copies take storage, so agree how long to keep them.

**How you'd know it's getting worse**

- Re-running an old model's set-up should reproduce its result; make that an automatic check.
- The data used to train and the data used to test are compared every time.
- An [alert](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") fires if anyone trains a model without recording exactly which data it used.

#### ⚙️ The technical version, for the interview

**Why this**

Hash splits and immutable snapshots make any result reproducible months later, and they cost almost nothing next to a random split on a mutable table.

**Where it breaks**

- [GPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models.") [kernels](glossary.md#g-svmknn "Classic classification methods. SVM (support vector machine) draws the widest possible boundary between two groups; a kernel lets it draw curved boundaries. KNN (k-nearest neighbours) labels a case by looking at the most similar past cases. Naive Bayes combines simple word or feature probabilities.") can be non-deterministic, so report the mean over a few seeds.
- A hash on the wrong key leaks across groups.
- Snapshots cost storage, so set a retention policy.

**How you'd know it's getting worse**

- Re-running a registered model's config reproduces its metric within tolerance. Make that a [CI](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.") test.
- Train/test feature distributions are compared on every run.
- Alert when a run is logged without a data hash.

### 🎤 Say it in the room

> "I treat every result as a function of five things: data version, code version, config, seed and environment. All five are pinned and logged. Data is immutable snapshots in Parquet, processed with Spark or Polars and streamed in batches. Splits are deterministic hashes on the right entity, or time-based when the task is forecasting, and features are built point-in-time so nothing leaks from the future. Every run goes to MLflow with its git SHA and data hash, and everyone evaluates through one frozen harness. The test I'd add to CI: re-run a registered model's config and check we get its number back."

### Follow-ups they'll ask

The data doesn't fit in memory. What then?  
Stream it. Use Parquet row groups or a PyArrow dataset in batches, do out-of-core feature builds in Spark, Polars lazy frames or DuckDB, and use models that train incrementally or on distributed workers ([LightGBM](glossary.md#g-trees "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.") and XGBoost both have distributed modes). For [iteration](glossary.md#g-optimiser "Training adjusts a model in small steps. The learning rate is the size of each step. An epoch is one full pass through the training data. An optimiser (SGD, Adam) is the method that decides each step."), a [stratified](glossary.md#g-stratified "Sampling or splitting so each group keeps the same proportion as in the whole dataset, which matters for rare cases.") fixed sample is usually enough.

How do you stop leakage?  
Group or time splits, point-in-time joins, fitting scalers and [encoders](glossary.md#g-encoders "An encoder turns an input (text, an image) into a list of numbers that captures its meaning. A vision encoder does this for images. A projector is a small translator that reshapes the vision encoder's numbers into the format a language model expects.") on train only (inside a Pipeline), and a smell test: if one feature alone gives near-perfect AUC, it's probably the answer in disguise.

What is data leakage, and how does it hurt?  
Information available at training time that won't exist at prediction time: a "claim closed" flag, future payments, statistics computed on the whole dataset, or the same claimant on both sides of a split. Validation scores look superb, and production performance collapses. Prevent it with time or group splits, point-in-time features, preprocessing fitted inside each training [fold](glossary.md#g-crossval "Testing a model several times on different slices of the data and averaging, so one lucky or unlucky slice doesn't decide the result."), and suspicion of any single feature that's "too good".

How do you version datasets, models and experiments?  
Data: immutable snapshots with a content hash (DVC, Delta or Iceberg, dated partitions). Code: git. Experiments: a tracker (MLflow, W&B) logging parameters, metrics, artefacts, git SHA and data hash per run. Models: a registry with stages (staging, production) linking each model to the run and data that produced it. [Prompts](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") and retrieval configs are versioned like code (Chapter 27).

Why not just random_state=42 on train_test_split?  
That works until the data changes. Add one row and every assignment can move. A hash of the ID keeps old rows where they were.

---
[← Prelude](00-prelude.md) · [Contents](../README.md#chapters) · [Chapter 2 →](02-bias.md)
