[← Chapter 33](33-breadth.md) · [Contents](../README.md#chapters)

# Finale · "Walk me through a project": tell this one

*Asked in: AI Eng · Round 2 · Q1 · Wipro · Round 2 · Q1 · AIMLInterviews · behavioural · Accenture GenAI · R1 · Q7 · Accenture AI/ML · R1 · Q5 · Accenture AI/ML · Deployment round · Bain · R1–R3 · Core-18 · Q18*

> Walk me through an ML project you developed. Explain the problem statement, data preparation, model architecture, loss function, training strategy, and evaluation.

> Walk me through an AI/ML project: architecture, data pipeline, model selection, deployment.

> Bain: explain your projects, the technical decisions you made, one GitHub project end to end, why you built it, and your modelling choices. Draw the end-to-end ML pipeline. Accenture: describe a challenging project issue and its solution.

> **📁 The case file · Finale** · claims stage: **Run & improve**
>
> **The business problem:** "Walk me through a project." You have two minutes and an interviewer who will ask follow-up questions.
>
> **What this chapter builds:** The whole Bernoulli Re system turned into a clear project story: the problem, the decisions, the trade-offs, what went wrong, and the measured result, plus answers to the usual behavioural questions.
>
> **Goes in → comes out:** Everything you built → a two-minute story you can defend under questioning
>
> **Why it matters to Bernoulli Re:** This is the answer that most often decides the interview.
>
> **Next:** Your interview.
>
> **My update for the tech lead, in plain language:** *This is the whole project as I'd present it in two minutes: the problem, my key decisions and their trade-offs, what went wrong and how we caught it, and the measured result.*

You've just built one. Every chapter was a section of this answer. Swap in your real project and your measured numbers, and keep the skeleton: interviewers score structure, ownership ("I chose… because…") and honesty about what broke.

![The hero's journey](../art/walkthrough.svg)

> **The muse: The hero's journey.** In 1949 Joseph Campbell argued that myths across the world share one shape. A hero is called from the ordinary world, meets trials, faces a central ordeal, and returns changed, bringing an elixir home to the village. Stories with this shape are remembered, because they're how humans have always told each other what happened.
>
> **The bridge.** Your project walkthrough is a hero's journey. The call is the business problem. The trials are data, model and loss choices, each with a trade-off. The ordeal is the thing that broke (don't hide it, it's the best part). The elixir is measured impact and what you'd do differently. Tell it in that order and the interviewer will remember it.

| Section            | What to say (the Bernoulli Re version)                                                                                                                                                                                        | Chapters      |
|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------|
| Problem            | Business goal, ML framing, success metric. "Investigators can review 200 claims a month at a 1.5% base rate; rank new claims so those 200 catch as much leakage as possible. Success is precision@200 against random review." | Brief         |
| Data pipeline      | Sources, volume, versioned snapshots, point-in-time features, group or time splits, how leakage was prevented                                                                                                                 | 1, 10, 11     |
| Model selection    | Baseline first, candidates, why the winner: logistic regression, then random forest, then LightGBM; a paired comparison with a corrected test                                                                                 | 2, 4, 6       |
| Architecture       | Triage model + RAG over documents + similar-claims search + an agent with human approval                                                                                                                                      | 9, 14, 15, 19 |
| Loss               | Weighted binary cross-entropy (scale_pos_weight), and why not MSE or plain accuracy                                                                                                                                           | 3, 5          |
| Training strategy  | Time-based train/validation/test, early stopping on validation PR-AUC, tuning, seeds, experiment tracking                                                                                                                     | 1, 2          |
| Evaluation         | PR-AUC to compare, precision@200 to operate, calibration, segment checks, then an A/B or shadow run                                                                                                                           | 5, 6, 17      |
| Deployment         | FastAPI + Docker, latency targets, batching, monitoring, rollback                                                                                                                                                             | 20, 21        |
| Impact and lessons | Measured result, what broke (the hours-for-days bug), what you'd do differently                                                                                                                                               | 21            |

### The deep-dive kit

**Justifying decisions: keep a decision log.** For every major choice, be ready with five lines: the options considered, the criteria (accuracy, latency, cost, explainability, team skills), the choice, the evidence (a number from an experiment), and *what would change your mind*. That last line is what makes it a trade-off rather than a preference.

**Walking through a GitHub project**, in this order: the problem and who it's for (README first line), a one-diagram architecture, data flow from input to output, the two or three hardest technical decisions, how you tested it (unit tests, evaluation set, CI), results against a baseline, known limits, and what's next. Keep the repo itself interview-ready: a clear README with a diagram, pinned dependencies, a one-command run, and tests.

**Drawing the end-to-end pipeline** (practise until you can draw it in 90 seconds):

#### Offline

**Sources**DB, events, docs

**Ingest**Versioned snapshots

**Features**Point-in-time, feature store

**Train**Tracked, seeded

**Evaluate**Frozen harness

**Registry**Model + data hash

#### Online

**Request**

**Online features**

**Model service**FastAPI, Docker, K8s

**Decision**Threshold, rules, human

**Log**Inputs, outputs, version

#### Feedback loop

**Labels mature**

**Monitor**Drift, quality, cost

**Retrain trigger**

**Shadow, canary**

**The GenAI version of the story** (Accenture GenAI R1 Q7, AI/ML R1 Q5): "Adjusters spent 20 minutes per claim searching policy wordings. I built a RAG assistant: layout-aware parsing with stitched tables, structure-aware chunks, hybrid retrieval plus a cross-encoder, cited answers with abstention, and a LangGraph agent that pauses for approval. I evaluated it with a 300-question golden set, tracking recall@k, faithfulness and citation accuracy in CI. The hardest problem was answer quality dropping when new policy versions arrived. I traced it to near-duplicates crowding the reranker, and fixed it with version metadata and deduplication. Then I measured time saved per claim against the old process."

**"A challenging issue and its solution"** (STAR: situation, task, action, result): use the Monday the accuracy fell (Chapter 27). An upstream release sent hours instead of days. You found it with segment-level drift tests, rolled back, fixed the pipeline, and added a range test so it couldn't recur. Close with the lesson: monitoring by segment, not just in aggregate.

### The code: the training loop you describe

```python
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
```

📄 [`code/99-finale/c12_project.py`](../code/99-finale/c12_project.py). Output when run:

    base rate 1.456%   PR-AUC 0.209
    precision@200: 27.00%  (random review: 1.46%)

Synthetic data, so these are not results to claim. In your answer, quote what you actually measured, and say what it was compared against.

### ⚖️ The trade-off card

**Why this**

A fixed outline (problem, data, model, how it learns, testing, launch, business impact) keeps a two-minute answer complete and gives the interviewer natural follow-up points.

**Where it breaks**

- Listing tools instead of decisions.
- Saying 'we' without saying what you did.
- Numbers with nothing to compare them to.
- Hiding what went wrong, which is usually the most convincing part.

**How you'd know it's getting worse**

- Rehearse with a timer: two minutes for the overview, five minutes on any part.
- If you can't name the trade-off behind a choice, re-read that chapter.

#### ⚙️ The technical version, for the interview

**Why this**

A fixed skeleton (problem, data, model, loss, training, evaluation, deployment, impact) keeps a two-minute answer complete and gives the interviewer hooks for follow-ups.

**Where it breaks**

- Listing tools instead of decisions.
- "We" with no "I".
- Numbers with no baseline.
- Hiding the failure. The failure story is usually the most convincing part.

**How you'd know it's getting worse**

- Rehearse with a timer: two minutes for the overview, and five-minute deep dives on any section.
- If you can't name the trade-off for a choice, that's the chapter to re-read.

### The behavioural round: stories, not adjectives

Prepare six to eight stories from real work in **STAR** form (situation, task, action, result), each tagged with what it proves (ownership, conflict, failure, influence, delivery under pressure). Most questions are answered by re-angling one of them. Keep each to about two minutes, with "I" for your actions and a number in the result.

| Question                                                                | What a strong answer contains                                                                                                                                         |
|-------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Tell me about yourself.                                                 | Ninety seconds: present role → the thread of past roles that leads here → why this role is the next step. End on what you want to build.                              |
| Describe your internships and previous project experience. (Bain R1 Q4) | Two or three experiences, each in one line of context + one decision you owned + one result. Point to the one you'd like to deep-dive and set up that conversation.   |
| What's your proudest project?                                           | The hero's journey above: a hard problem, a decision with a trade-off, the thing that broke, a measured result.                                                       |
| Why do you want to work here?                                           | Their specific problem (read the job description: Stripe's adversarial fraud, Apple's on-device scale), how your experience maps to it, and what you want to learn.   |
| How do you manage projects under pressure?                              | Scope cuts made explicit, risks surfaced early, a simple version shipped first, stakeholders updated before they ask.                                                 |
| Explaining technical challenges to non-technical stakeholders?          | Lead with the decision and its business impact, use one analogy (this course's muses are practice), show the trade-off as options with costs, never hide uncertainty. |
| A conflict with a team member.                                          | Disagree on substance not people, seek the data that would settle it, commit once decided, and say what you learned about the other view.                             |
| A time you made a mistake.                                              | A real one, owned without excuses, the fix, and the change you made so it can't recur (the range test in Chapter 27 is a model answer).                               |
| How do you stay up to date in ML?                                       | A deliberate, small system: a few sources, release notes of the tools you use, and reproducing one idea a month on real data.                                         |

### 🎤 Say it in the room

> "The problem: investigators could review 200 claims a month, about 1.5% of claims involved leakage, and review was essentially random. I framed it as ranking, with success measured as precision at 200. Data: two million historical claims as versioned snapshots, point-in-time features, and a time-based split so we never trained on the future. I started with logistic regression, then a random forest, then LightGBM. LightGBM won in a paired, repeated cross-validation with a corrected t-test. Loss was weighted binary cross-entropy for the imbalance, with early stopping on validation PR-AUC. We evaluated on a later month, chose the threshold at reviewer capacity, then shadow-ran it before going live. It ships as a FastAPI service in Docker with drift monitoring, which paid off when an upstream change started sending hours instead of days. We caught it by segment, fixed the pipeline and added a range test. If I did it again, I'd build the golden evaluation sets on day one."

**A(rl)I-math · Interview Forge**, taught by Arli Bru. Bernoulli Re and all its data are fictional. Code samples were run with Python 3.13, scikit-learn, LightGBM, XGBoost, LangGraph, FastAPI and pdfplumber; outputs are shown under each file.

Before every answer, three questions: why this, where does it break, and how would I know it's getting worse?

---
[← Chapter 33](33-breadth.md) · [Contents](../README.md#chapters)
