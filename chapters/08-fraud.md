[← Chapter 7](07-experiments.md) · [Contents](../README.md#chapters) · [Chapter 9 →](09-transformers.md)

# Chapter 8 · Fraud that fights back: adversaries, late labels and graphs

*Asked in: role · implied · Bain · Round 4 · AIMLInterviews · system design*

> Questions the Stripe Transaction Risk role implies: How do you build fraud models when [labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") are noisy, delayed and adversarial? How do you evaluate a model whose own decisions hide the labels? Where do graph signals, [transformers](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") over payment sequences and [LLMs](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") fit?

> Bain, Round 4: design an end-to-end solution for a real-world business scenario. Explain the architecture, components and data flow, and justify the design.

> **📁 The case file · Chapter 8** · claims stage: **Triage**
>
> **The business problem:** A few months after [launch the model](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.") got steadily worse, because organised fraudsters noticed what was being flagged and changed their behaviour.
>
> **What this chapter builds:** Ways to keep up: wait until fraud has been confirmed before treating a case as fraud; keep a small random sample of claims checked regardless of score so the model's real performance stays measurable; and link claims that share phone numbers, addresses or bank accounts to expose organised groups.
>
> **Goes in → comes out:** Claims plus the links between them → a model that keeps pace with organised fraud
>
> **Why it matters to Bernoulli Re:** Fraud rings are where the largest losses are, and they adapt quickly.
>
> **Next:** Part II, Chapter 9: reading the documents.
>
> **My update for the tech lead, in plain language:** *Performance slipped after launch because organised fraudsters adapted to what we flag. I've changed three things: we wait for fraud to be confirmed before learning from a case, a small random sample of claims is reviewed whatever the score so we can measure honestly, and claims sharing phones, addresses or bank accounts are linked. The random checks cost some investigator time, which I'd like you to approve.*

New words in this chapter, explained in the glossary:[Likelihood, MLE and MAP](glossary.md#g-likelihood)[Label (outcome)](glossary.md#g-label)[Transformer and attention](glossary.md#g-transformer)[Large language model (LLM)](glossary.md#g-llm)[Deployment, container and Docker](glossary.md#g-deploy)[Precision and recall](glossary.md#g-precrec)[Queue](glossary.md#g-queue)[Retraining](glossary.md#g-retrain)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Feature](glossary.md#g-feature)[Embedding](glossary.md#g-embedding)[Feature store and training-serving skew](glossary.md#g-featurestore)[A/B test and shadow mode](glossary.md#g-abtest)[Monitoring and alerts](glossary.md#g-monitoring)[Drift](glossary.md#g-drift)[Probability score and threshold (cut-off)](glossary.md#g-score)[Machine learning, AI and deep learning](glossary.md#g-ml)[Attention heads, layers and parameters](glossary.md#g-multihead)[Exploration, propensity and inverse propensity weighting](glossary.md#g-exploration)[Red-teaming and jailbreaks](glossary.md#g-redteam)[Neural network](glossary.md#g-neural)[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Clustering and anomaly detection](glossary.md#g-clustering)[Data leakage](glossary.md#g-leakage)[Latency](glossary.md#g-latency)[Overfitting (memorising)](glossary.md#g-overfitting)[Supervised and unsupervised learning](glossary.md#g-supervised)

Three months after launch, the triage model's [precision](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.") slipped every week. Nothing was broken. The fraudsters had read our rejections and adapted: smaller claims, new email domains, fresh bank accounts. Most ML assumes the world ignores your model. Fraud is the case where the world studies it. Lewis Carroll's Red Queen put it best: here, you must run as fast as you can just to stay in the same place.

![The Red Queen's race](../art/fraud.svg)

> **The muse: The Red Queen's race.** In Lewis Carroll's *Through the Looking-Glass* (1871), Alice runs hand in hand with the Red Queen as fast as she can, and finds they haven't moved. In this country, the Queen explains, it takes all the running you can do to keep in the same place. Evolutionary biologists borrowed the image for predators and prey locked in an arms race.
>
> **The bridge.** Fraud models live in the Red Queen's country. Every model you ship teaches attackers what it sees, and they adapt. A fraud system that stops retraining, stops exploring and stops measuring on fresh labels isn't standing still. It's falling behind.

### A design formula for any business scenario

> **💡 In plain words**
>
> A nine-step checklist you can use to design any machine-learning system in an interview, shown here for fraud and market abuse. In plain terms:
>
> 1\. **What decision are we making?** For each event, allow it, block it or send it to a person. 2. **How will we know it works?** Measures in testing, plus measures in live use such as losses prevented and good customers wrongly blocked. 3. **Start simple:** some rules, one model and a review [queue](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait."). 4. **What data do we have?** Confirmed cases arrive late and are sometimes wrong. 5. **What inputs?** How fast activity is happening, which devices and accounts are linked, and the history of each account. 6. **Which model, tested how?** A tree-based model first, tested in time order on cases that have been confirmed. 7. **How does it run live?** Fast enough to decide in a fraction of a second, with rules as a safety net. 8. **How is it launched?** Silently first, then on a small share of traffic. 9. **How is it kept healthy?** Watch for change and [retrain](glossary.md#g-retrain "Training a model again on more recent data so it keeps up with a changing world.").

The AIMLInterviews guide recommends a nine-step formula for ML system design. It's a strong spine for Bain's Round 4, and here it is applied to fraud:

| Step                                                                                                                                                                                           | Applied to fraud                                                                                                                                                                                                                                                                                                                                                                                                          |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Problem formulation                                                                                                                                                                        | Score each event (signup, trial, payment, claim) for fraud; decide allow, block or review. The business goal is losses prevented minus good customers blocked.                                                                                                                                                                                                                                                            |
| 2\. Metrics                                                                                                                                                                                    | Offline: [PR-AUC](glossary.md#g-auc "Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare."), recall at a fixed false-positive rate. Online: fraud loss rate, block rate, false-decline rate, review hit rate. |
| 3\. Architecture (MVP)                                                                                                                                                                         | Rules + one model + a review queue, then grow                                                                                                                                                                                                                                                                                                                                                                             |
| 4\. Data                                                                                                                                                                                       | Events, chargebacks and disputes (labels, delayed), analyst decisions (noisy), network-wide signals                                                                                                                                                                                                                                                                                                                       |
| 5\. [Features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.")              | Velocity counts over windows, device and IP fingerprints, graph features, sequence [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers."), merchant context                                                                                                                                          |
| 6\. Model and offline evaluation                                                                                                                                                               | GBDT baseline; transformers over event sequences; graph models; time-split evaluation with matured labels only                                                                                                                                                                                                                                                                                                            |
| 7\. Prediction service                                                                                                                                                                         | Real-time scoring in tens of milliseconds, an online [feature store](glossary.md#g-featurestore "A feature store computes and stores model inputs once, so training and the live system use exactly the same values. Training-serving skew is when they differ, so the live model sees different inputs from what it learned on."), rules as a safety net                                                                 |
| 8\. Online testing and deployment                                                                                                                                                              | [Shadow](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers."), then canary, with a random holdout to keep unbiased labels                                                                                                                                |
| 9\. Scaling, [monitoring](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") and updates | [Drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") and attack detection, frequent retraining, per-customer [thresholds](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it.") and models  |

### What makes fraud different

> **💡 In plain words**
>
> Most [machine learning](glossary.md#g-ml "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound.") assumes the world sits still while you model it. Fraud and market abuse break that assumption in several ways, one per bullet:
>
> **Late answers:** fraud is often confirmed weeks later, so recent weeks look falsely clean. Only learn from periods old enough for the answers to have arrived. **Wrong answers:** some cases are mislabelled, so don't trust every label equally. **Missing answers:** if you block something, you never find out whether it really was fraud. Let a small random sample through, or review it anyway, so you can measure honestly. **Opponents who adapt:** fraudsters change tactics as soon as they notice what's caught, so retrain often and rely on signals that are hard to fake. **Networks:** rings reuse the same phones, cards and accounts, which only shows up when you link records together. **Sequences:** the order of events (sign up, small test payment, big purchase) is itself a pattern.
>
> AI assistants help investigators write up cases, but are too slow and unpredictable for the split-second decision itself.

- **Delayed labels.** Chargebacks arrive weeks later, so last week looks falsely clean. Train and evaluate only on matured windows, and model the maturity curve.
- **Noisy labels.** "Friendly fraud", disputes lost for paperwork reasons, analyst disagreement. Use robust losses, label-quality [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words."), and audits.
- **[Selective labels](glossary.md#g-exploration "If a system only ever acts on its own choices, it never learns what would have happened otherwise. Exploration deliberately tries other options sometimes. Propensity is the probability the system chose an action; weighting outcomes by its inverse corrects for the system's own bias.").** You never learn whether a *blocked* payment was fraud. Keep a small random exploration holdout and correct with inverse propensity weights, or the model trains only on what it already let through.
- **Adversarial drift.** Attackers probe and adapt, so concept drift is constant. Retrain often, favour signals that are expensive to fake (network-level behaviour), and [red-team](glossary.md#g-redteam "Red-teaming is deliberately attacking your own system to find weaknesses. A jailbreak is a trick that gets an AI to break its rules. OWASP publishes the standard list of top security risks for AI applications.") your own model.
- **Graph intelligence.** Fraud rings reuse cards, devices, IPs and addresses. Connected components, shared-entity counts and graph [neural networks](glossary.md#g-neural "A model made of many layers of simple calculations, loosely inspired by the brain. Each layer transforms its inputs a little, and together they can learn very complex patterns.") expose them where single-account features can't.
- **Sequences.** A transformer over a customer's event history (signup → trial → small test payments → big purchase) learns patterns no hand-written velocity feature captures.
- **LLMs and [agents](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.")** help analysts summarise cases, explain decisions, and investigate emerging threats. Keep them out of the millisecond decision path.
- **Customisation.** Large customers have different risk appetites. Expose per-customer thresholds, rules and [fine-tuned](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") heads on a shared backbone.

&nbsp;

    P(Y = 1 | X) observed only where decision = allow  ⇒  estimate with weights 1 / P(allow | x)

*Inverse propensity scoring: a 2% random holdout of would-be-blocked events, each weighted by 50, repairs the blind spot.*

### The code

```python
# Fraud that fights back: graph signals, label delay, and evaluating a model that hides its own labels
import numpy as np
rng = np.random.default_rng(31)

# 1. GRAPH: accounts linked by shared cards/devices/IPs. Fraud rings share infrastructure.
def components(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]       # path halving
        return x
    for a, b in edges:
        parent[find(a)] = find(b)                              # union
    return np.array([find(i) for i in range(n)])

n = 10_000
edges = [(rng.integers(n), rng.integers(n)) for _ in range(3_000)]          # ordinary sharing
ring = rng.choice(n, 40, replace=False)
edges += [(ring[i], ring[(i + 1) % 40]) for i in range(40)]                 # a ring chained through shared devices
comp = components(n, edges)
size = np.bincount(comp)[comp]                                              # feature: cluster size
print(f"ring members' cluster size {np.median(size[ring]):.0f} vs typical {np.median(size):.0f}")

# 2. LABEL DELAY: chargebacks arrive weeks later. Recent data looks falsely clean.
true_rate = 0.01
days_since = np.arange(0, 120)
matured = 1 - np.exp(-days_since / 30)                                      # share of fraud reported by now
for d in (7, 30, 90):
    print(f"day {d:>2}: observed fraud rate {true_rate * matured[d]:.3%} (true {true_rate:.1%})")

# 3. SELECTIVE LABELS: blocked payments never get a label. Keep a small random holdout.
N = 200_000
score = rng.beta(1, 30, N)
fraud = rng.random(N) < score * 2                                           # truth (unknown in practice)
block = score > 0.12
explore = rng.random(N) < 0.02                                              # 2%: let through regardless
labelled = ~block | explore
w = np.where(block & explore, 1 / 0.02, 1.0)                               # inverse propensity weight
naive = fraud[labelled & ~block].mean()
ipw = np.sum(w[labelled] * fraud[labelled]) / np.sum(w[labelled])
print(f"fraud rate: naive on allowed {naive:.3%} | IPS-corrected {ipw:.3%} | truth {fraud.mean():.3%}")
```

📄 [`code/08-fraud/c31_fraud.py`](../code/08-fraud/c31_fraud.py). Output when run:

    ring members' cluster size 126 vs typical 1
    day  7: observed fraud rate 0.208% (true 1.0%)
    day 30: observed fraud rate 0.632% (true 1.0%)
    day 90: observed fraud rate 0.950% (true 1.0%)
    fraud rate: naive on allowed 5.941% | IPS-corrected 6.682% | truth 6.492%

### ⚖️ The trade-off card

**Why this**

Looking across all claims spots organised fraud before any single claim looks odd, and links like shared phones or bank accounts are hard for fraudsters to fake. Reviewing a small random sample of claims is the price of measuring honestly.

**Where it breaks**

- The random sample lets some fraud through on purpose, so budget for it.
- Links between claims must only use information known at the time.
- Very detailed models can be too slow for real-time decisions.

**How you'd know it's getting worse**

- Weekly: of the claims flagged, how many were confirmed fraud.
- Complaints from genuine customers who were held up.
- New clusters of linked claims, or many scores sitting just under the cut-off, which suggests fraudsters are testing it.
- The fraud rate in the random sample against what the model expects.

#### ⚙️ The technical version, for the interview

**Why this**

The network sees attacks before any single customer does. Graph and sequence signals are costly for attackers to fake. Exploration holdouts are the price of honest labels.

**Where it breaks**

- Exploration lets some fraud through deliberately: budget it.
- Graph features [leak](glossary.md#g-leakage "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.") if built with future edges.
- Sequence models are heavy at millisecond [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.").
- Per-customer models [overfit](glossary.md#g-overfitting "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.") small customers.

**How you'd know it's getting worse**

- Precision at a fixed block rate on matured labels, weekly.
- False-decline complaints.
- New-pattern alerts: novel clusters in the graph, rising scores just under the threshold (probing).
- Holdout fraud rate against the model's estimate.

### 🎤 Say it in the room

> "Fraud breaks three assumptions: labels are late, labels are noisy, and the world reacts to your model. So I train and evaluate only on matured windows, weight or audit noisy labels, and keep a small random holdout of would-be-blocked traffic, corrected with inverse propensity weights. Otherwise the model only ever learns from what it chose to allow. For signals I lean on what's expensive to fake: network-wide velocity, graph features like shared devices and cards and connected components, and sequence models over the event history. LLMs help analysts, not the 20-millisecond path. Then it's an arms race: frequent retraining, drift and probing detection, per-customer thresholds. I'd structure the whole design with the nine-step formula: problem, metrics, MVP, data, features, models, serving, online testing, monitoring."

### Follow-ups they'll ask

How do you pick the threshold?  
From costs: fraud loss avoided against margin lost on false declines and review costs, per segment, revisited as attacks move.

How do you detect a new attack early?  
[Unsupervised](glossary.md#g-supervised "Supervised learning learns from past examples where the right answer is known. Unsupervised learning looks for structure, such as groups or oddities, when no answers are recorded.") signals on fresh traffic: new dense graph clusters, shifts in score distributions just under the threshold, spikes in rarely seen feature combinations, and analyst feedback loops.

---
[← Chapter 7](07-experiments.md) · [Contents](../README.md#chapters) · [Chapter 9 →](09-transformers.md)
