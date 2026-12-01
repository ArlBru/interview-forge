[← Chapter 6](06-imbalance.md) · [Contents](../README.md#chapters) · [Chapter 8 →](08-fraud.md)

# Chapter 7 · Is the new model better, or just luckier?

*Asked in: AI Eng · Round 1 · Q7*

> How would you design an ML experiment to compare two different models? Explain [hypothesis](glossary.md#g-hypothesis "A hypothesis is a claim to test. The null hypothesis is the 'nothing is going on' version (the two models are equally good); a test asks whether the data is surprising enough to reject it."), metrics, [validation](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test)."), and statistical [significance](glossary.md#g-significance "A way to judge whether a difference is real or could easily be chance. The p-value is the probability of seeing a difference this large if there were really no difference.").

> **📁 The case file · Chapter 7** · claims stage: **Triage**
>
> **The business problem:** A new model beat the old one by a very small margin in one test. The director asks whether that is real or luck.
>
> **What this chapter builds:** A fair testing procedure: both models are tested on exactly the same claims, the result is checked with a statistical test that measures how likely it is to be chance, and the new model runs alongside the old one on live claims before it replaces it.
>
> **Goes in → comes out:** Two candidate models → an evidence-based decision on which one to use
>
> **Why it matters to Bernoulli Re:** Changes are made because they are proven to help, not because one test looked good.
>
> **Next:** Chapter 8: when fraudsters adapt.
>
> **My update for the tech lead, in plain language:** *The new model's lead over the old one was small, so I ran a fair, repeated test on identical data before recommending it. I'll only recommend switching when the gain is bigger than what chance alone would produce, and after a trial running alongside the old model. That costs a few weeks, but it avoids switching on a fluke.*

New words in this chapter, explained in the glossary:[Hypothesis and null hypothesis](glossary.md#g-hypothesis)[Training, validation and test data](glossary.md#g-split)[Statistical significance and p-value](glossary.md#g-significance)[Decision trees, random forests and gradient boosting](glossary.md#g-trees)[Logistic regression, ridge and lasso](glossary.md#g-lr)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Fairness and proxy features](glossary.md#g-fairness)[Precision and recall](glossary.md#g-precrec)[Guardrails](glossary.md#g-guardrails)[Latency](glossary.md#g-latency)[Calibration](glossary.md#g-calibration)[Stratified sampling and splits](glossary.md#g-stratified)[Cross-validation](glossary.md#g-crossval)[Confidence interval and standard error](glossary.md#g-ci)[Multiple comparisons (Holm, Bonferroni, deflated Sharpe)](glossary.md#g-multiple)[A/B test and shadow mode](glossary.md#g-abtest)[McNemar's test, corrected t-test and bootstrap](glossary.md#g-mcnemar)[Parent–child retrieval, overlap and breadcrumbs](glossary.md#g-parentchild)[Bias and variance](glossary.md#g-biasvar)[CI/CD, tests and regression suites](glossary.md#g-cicd)[ReAct, function calling and structured output](glossary.md#g-react)[F1 score and confusion matrix](glossary.md#g-f1)[Drift](glossary.md#g-drift)[Data leakage](glossary.md#g-leakage)[Overfitting (memorising)](glossary.md#g-overfitting)

[LightGBM](glossary.md#g-trees "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.") beat [logistic regression](glossary.md#g-lr "Logistic regression is the classic simple model for yes/no outcomes. Ridge (L2) and lasso (L1) are versions that penalise large weights to avoid overfitting; lasso can switch unhelpful features off entirely. Huber is a version that isn't thrown by extreme values.") by 0.004 [PR-AUC](glossary.md#g-auc "Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare.") on one split. The claims director asked the only question that matters: "Is that real?" In 1935 Ronald Fisher designed an experiment to test a lady who said she could tell whether milk was poured into the cup before the tea. The logic hasn't changed: decide the test before you look, and ask how surprising the result would be if nothing were going on.

![The lady tasting tea](../art/experiments.svg)

> **The muse: The lady tasting tea.** At Rothamsted in the 1920s, the statistician Ronald Fisher met a colleague, Muriel Bristol, who said she could taste whether milk had been poured before the tea. Rather than argue, he designed a test: eight cups, four of each, served in random order. If she were only guessing, the chance of sorting all eight correctly is 1 in 70. The story is said to end with her getting them right.
>
> **The bridge.** Every model comparison is this tea party. Decide the test before pouring, randomise, pair the conditions, and ask how surprising the result would be if there were no real difference. A 0.004 gain on one split is a lady guessing one cup.

### The design, in order

> **💡 In plain words**
>
> A recipe for a fair test, in the order you'd do it.
>
> 1\. **Write down what you're testing before you look**: "the new model is better", plus the smallest improvement that would be worth the switch. 2. **Pick one main measure** tied to the business, plus safety checks that must not get worse (speed, [fairness](glossary.md#g-fairness "Fairness means a model doesn't treat groups of people unjustly. A proxy feature is an input that stands in for a protected trait, such as a postcode standing in for ethnicity.")). 3. **Test both models on exactly the same data slices**, repeated several times, in time order if time matters. 4. **Check whether the difference is bigger than chance**, and report a range, not just a yes or no. 5. **If you tried many versions, raise the bar**, because one will look good by luck. 6. **Finally, a live trial** with a size decided in advance and no peeking at results until it's finished.
>
> Rosa's version: decide in advance that the new sourdough must sell at least 5% more, over at least four weeks, before she reads the till.

- **Hypothesis, written first.** H₀: the mean difference in PR-AUC between B and A is 0. H₁: B is better. State the minimum gain worth shipping (practical significance).
- **Metrics.** One primary metric (PR-AUC, or [precision@200](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.")), plus [guardrails](glossary.md#g-guardrails "Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take."): [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer."), [calibration](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?"), fairness across segments.
- **Validation.** Both models on *identical* splits (paired), with repeated [stratified](glossary.md#g-stratified "Sampling or splitting so each group keeps the same proportion as in the whole dataset, which matters for rare cases.") k-fold, or rolling time-based [folds](glossary.md#g-crossval "Testing a model several times on different slices of the data and averaging, so one lucky or unlucky slice doesn't decide the result.") if time matters. The same preprocessing inside each fold. A final held-out test used once.
- **Significance.** A paired test on the per-fold differences, with a [confidence interval](glossary.md#g-ci "A standard error measures how much an estimate would vary if you repeated the study. A confidence interval is the range the true value probably lies in."), not just a p-value.
- **[Multiple comparisons](glossary.md#g-multiple "If you test many ideas, some will look good by luck. Corrections like Holm and Bonferroni raise the bar for each test; the deflated Sharpe ratio does the same for investment strategies.").** Compared ten variants? Correct for it (Holm or Bonferroni), or you'll "discover" noise.
- **Online.** Finally an [A/B](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") test with a fixed sample size from a power calculation, the right randomisation unit, a sample-ratio-mismatch check, and no peeking.

### The maths

> **💡 In plain words**
>
> Two statistical tests, in words.
>
> **The [corrected t-test](glossary.md#g-mcnemar "Statistical tests for comparing two models fairly. McNemar's test looks only at cases where the models disagree. The corrected t-test handles repeated tests on overlapping data. The bootstrap resamples the data many times to show how much a result could vary.").** When you test two models on five data slices, the slices [overlap](glossary.md#g-parentchild "Refinements to chunking. Overlap repeats a little text between neighbouring chunks so nothing is cut in half. Breadcrumbs attach the section title to each chunk. Parent–child retrieval searches small chunks but hands the AI the bigger section they came from.") in their training data, so the five results aren't truly independent. A normal test would be overconfident. Nadeau and Bengio's correction makes the uncertainty bigger to account for that overlap. Read the formula as: average improvement (d̄) divided by a corrected measure of how much the improvement varies.
>
> **McNemar's test.** With a single test set, ignore every case both models got right or both got wrong. Look only at the disagreements: b cases where only A was right, c where only B was right. If the models were equally good, b and c should be similar; the formula measures how surprising the actual gap is.

Cross-validation folds share training data, so the per-fold differences aren't independent and a naive t-test is overconfident. Nadeau and Bengio (2003) inflate the [variance](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.") to correct for this:

    t = d̄ / √( (1/k + n_test/n_train) · s_d² )   with k − 1 degrees of freedom

With a single shared test set, **McNemar's test (1947)** looks only at the disagreements: b cases A got right and B got wrong, and c cases the other way round.

    χ² = (|b − c| − 1)² / (b + c)   with 1 degree of freedom

> 🎛️ **Interactive figure:** McNemar's test: only the disagreements count. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#experiments).

### The code

```python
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
```

📄 [`code/07-experiments/c06_compare.py`](../code/07-experiments/c06_compare.py). Output when run:

    mean PR-AUC gain +0.179   bootstrap 95% CI [+0.168, +0.190]
    corrected t = 11.66, p = 0.0000
    McNemar chi2 = 7.35, p = 0.0067

### ⚖️ The trade-off card

**Why this**

Testing both models on exactly the same data removes luck from the comparison, and a proper statistical test shows whether the improvement is real and how large it is.

**Where it breaks**

- Checking the results again and again until they look good makes false wins likely.
- Gains in testing can shrink in real use because people [react](glossary.md#g-react "Ways an AI uses tools. Function calling: the model outputs a precise request to run a named tool with arguments. ReAct: the model alternates reasoning ('I need the policy') and acting (calling a tool). Structured output: the answer is forced into a fixed format like a form, so code can read it.") to the system.
- Shuffling data that has a time order makes results look better than they are.
- A statistically real gain can still be too small to matter to the business.

**How you'd know it's getting worse**

- The winner's lead shrinks when re-tested on fresh months.
- The real-world improvement is smaller than the tested improvement.
- The groups in a live trial end up different sizes, which suggests the trial is broken.

#### ⚙️ The technical version, for the interview

**Why this**

Paired designs remove the variance that comes from which split you happened to draw. A corrected test and a bootstrap interval show both whether the gain is real and how big it is.

**Where it breaks**

- Repeated peeking inflates [false positives](glossary.md#g-f1 "A confusion matrix counts the four outcomes: correctly flagged, wrongly flagged (false positives), wrongly missed (false negatives), correctly left alone. F1 combines precision and recall into one number.").
- Offline gains may not survive online, because of feedback loops and behaviour change.
- Shuffled CV on time-dependent data is optimistic.
- Statistical significance isn't business significance.

**How you'd know it's getting worse**

- The winner's margin shrinks when you re-test on fresh months.
- Online uplift is smaller than the offline gain.
- Sample-ratio mismatch in the A/B split.

### 🎤 Say it in the room

> "I write the hypothesis and the minimum worthwhile effect before running anything: H-zero, the two models have equal PR-AUC. I choose one primary metric tied to the business, plus guardrails like latency and calibration. Both models get identical folds, repeated stratified k-fold or time-based if there's [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable."), so the comparison is paired. Folds overlap, so I use the Nadeau–Bengio corrected t-test and report a bootstrap confidence interval. On a single test set, I'd use McNemar's test on the disagreements. If I tried many variants, I correct for multiple comparisons. The final proof is an A/B test with a pre-computed sample size and no peeking."

### Follow-ups they'll ask

What's statistical power?  
The probability of detecting a real effect of a given size. It sets your sample size before you start, and stops you running underpowered tests that "find nothing".

p = 0.03. Ship it?  
Only if the effect size is worth its cost and complexity, the guardrails hold, and it wasn't one of twenty tries.

Why not compare on the test set many times?  
Every look [leaks](glossary.md#g-leakage "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.") information. You end up [overfitting](glossary.md#g-overfitting "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.") to the test set. Keep it sealed for the final decision.

---
[← Chapter 6](06-imbalance.md) · [Contents](../README.md#chapters) · [Chapter 8 →](08-fraud.md)
