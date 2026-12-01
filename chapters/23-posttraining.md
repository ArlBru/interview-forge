[← Chapter 22](22-rl.md) · [Contents](../README.md#chapters) · [Chapter 24 →](24-agents.md)

# Chapter 23 · Post-training: from a text predictor to a helpful assistant

*Asked in: AIMLInterviews · post-training*

> From the AIMLInterviews 2026 question list: Compare [SFT](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model."), [DPO](glossary.md#g-rlhf "Ways of teaching a language model preferred behaviour after its first training. RLHF: people compare pairs of answers, a reward model learns their preferences, and the language model is trained (often with PPO) to score well. DPO learns directly from the comparisons, more cheaply. GRPO and verifiable rewards train on tasks where answers can be automatically checked, like maths."), GRPO and RLVR: the data they need, the extra models they require, and when to use each. Why does GRPO drop the critic? What are LoRA and QLoRA, and when is PEFT better than full fine-tuning?

> **📁 The case file · Chapter 23** · claims stage: **Decide & act**
>
> **The business problem:** The claims assistant must quote sources, admit when it doesn't know and decline what it shouldn't answer. A general AI model doesn't do this reliably.
>
> **What this chapter builds:** An explanation of how AI models are trained to follow instructions and preferred behaviour (first by examples, then by comparing good and bad answers), and when it is better to instruct or give documents than to [retrain](glossary.md#g-retrain "Training a model again on more recent data so it keeps up with a changing world.").
>
> **Goes in → comes out:** A general AI model → an assistant that follows Bernoulli Re's procedures
>
> **Why it matters to Bernoulli Re:** The assistant behaves in line with the company's standards, and money isn't spent on retraining that isn't needed.
>
> **Next:** Chapter 24: giving the assistant tools and an approval step.
>
> **My update for the tech lead, in plain language:** *We don't need to retrain the AI model itself. Clear instructions, examples and our own documents get the behaviour we want (cite sources, admit uncertainty, refuse restricted topics) at a fraction of the cost. I'd only revisit retraining if those stop being enough.*

New words in this chapter, explained in the glossary:[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[RLHF, reward model, PPO, DPO and GRPO](glossary.md#g-rlhf)[Retraining](glossary.md#g-retrain)[Reinforcement learning, reward and policy](glossary.md#g-rl)[Large language model (LLM)](glossary.md#g-llm)[Supervised and unsupervised learning](glossary.md#g-supervised)[KL divergence (KL penalty)](glossary.md#g-kl)[Drift](glossary.md#g-drift)[Token](glossary.md#g-token)[Loss function (scoring the model's mistakes)](glossary.md#g-loss)[Prompt and prompt engineering](glossary.md#g-prompt)[Likelihood, MLE and MAP](glossary.md#g-likelihood)[GPU and CPU](glossary.md#g-gpu)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Reward hacking and sycophancy](glossary.md#g-rewardhack)[Calibration](glossary.md#g-calibration)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[CI/CD, tests and regression suites](glossary.md#g-cicd)[Attention heads, layers and parameters](glossary.md#g-multihead)[Classification and regression](glossary.md#g-classreg)[Label (outcome)](glossary.md#g-label)

A pre-trained model has read the internet and will happily continue any text, including a rude one. The model our adjusters use is polite, follows instructions and declines what it shouldn't do. Everything between those two states is post-training, and it's [reinforcement learning](glossary.md#g-rl "Learning to make a sequence of decisions by trying actions and seeing their results. The reward is the score for each outcome; the policy is the learned rule for what to do in each situation.") (Chapter 22) meeting language.

![Pygmalion and Eliza](../art/posttraining.svg)

> **The muse: Pygmalion and Eliza.** In George Bernard Shaw's *Pygmalion* (1913), the phonetics professor Henry Higgins bets he can pass off the flower seller Eliza Doolittle as a duchess, by drilling her speech and manners until her raw talent comes out polished. In 1966 Joseph Weizenbaum named one of the first chatbots ELIZA after her.
>
> **The bridge.** Post-training is Higgins's method. The pre-trained model already has the talent: it has read everything. SFT is imitation drills (“say it like this”). Preference tuning is “this phrasing, not that one”. Reward-based RL is a coach scoring each attempt. Shaw's warning still applies: polish can outrun substance, so check that the duchess still knows the facts.

### The pipeline

> **💡 In plain words**
>
> How a raw [language model](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") becomes a helpful assistant, in stages.
>
> **Pre-training:** predict the next word across trillions of words; this is where its knowledge comes from. **[Supervised](glossary.md#g-supervised "Supervised learning learns from past examples where the right answer is known. Unsupervised learning looks for structure, such as groups or oddities, when no answers are recorded.") fine-tuning (SFT):** show it thousands of example requests with ideal responses, and train it to imitate them; this teaches format and manners. **Preference training:** people (or AI judges) compare two answers and pick the better. In **RLHF**, a separate "judge" model learns those preferences and the assistant is trained to please the judge, with a brake (the [KL penalty](glossary.md#g-kl "A measure of how different two probability distributions are. In post-training, a KL penalty stops the model drifting too far from its original behaviour while learning preferences.")) so it doesn't [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") too far. **DPO** skips the judge and learns from the comparisons directly. **Reasoning training** uses tasks with checkable answers, like maths: the reward is simply right or wrong. **GRPO** scores each of several answers against the group's average, which saves training a separate scoring model.
>
> The formulas say the same in symbols: DPO raises the chosen answer's probability more than the rejected one's; GRPO's advantage is "how much better than the group average was this answer?".

- **Pre-training:** self-supervised next-token prediction on trillions of [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens."). This is where knowledge comes from.
- **SFT (supervised fine-tuning):** [cross-entropy](glossary.md#g-loss "The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller.") on curated (instruction, ideal response) pairs. It teaches format and behaviour by imitation.
- **Preference alignment:** humans (or AI judges) compare two responses. *RLHF* trains a reward model on those preferences, then optimises the policy with PPO under a KL penalty that keeps it close to the SFT model. *DPO* skips both the reward model and the RL loop, optimising the preferences directly with a classification-style loss.
- **Reasoning RL (RLVR):** on tasks with checkable answers (maths, code), the reward is simply "correct or not". GRPO (from DeepSeek) samples a group of answers per [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") and scores each *relative to the group*, which removes the separate value network (critic) that PPO needs.

&nbsp;

    L_DPO = −log σ( β [ log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l) ] )

*Increase the chosen answer's [likelihood](glossary.md#g-likelihood "Likelihood measures how probable the observed data is under a model. Maximum likelihood (MLE) picks the settings that make the data most probable. MAP does the same but also includes a prior belief about sensible settings.") relative to the reference model more than the rejected one's. β controls how far the policy may drift.*

    GRPO advantage: Âᵢ = (rᵢ − mean(r₁..r_G)) / std(r₁..r_G)

*The group's own average replaces a learned critic as the baseline: cheaper, and it fits verifiable rewards.*

| Method      | Data                           | Extra models                      | Use when                                 |
|-------------|--------------------------------|-----------------------------------|------------------------------------------|
| SFT         | Demonstrations                 | None                              | Teaching a format, style or task         |
| RLHF (PPO)  | Preference pairs               | Reward model + critic + reference | Maximum control, at large budgets        |
| DPO         | Preference pairs               | Reference only                    | Simple, stable preference tuning         |
| GRPO / RLVR | Prompts with checkable answers | Reference (no critic)             | Reasoning: maths, code, structured tasks |

**PEFT:** LoRA (Chapter 10) trains low-rank adapters on a frozen model. QLoRA does it on a 4-bit-quantised base, so large models fine-tune on one [GPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models."). Prefer PEFT when data is modest, you need many task variants (swap adapters), or you want to limit catastrophic forgetting. Full fine-tuning is for large distribution shifts with plenty of data and compute.

### The code

```python
# Post-training in numbers: the DPO loss and GRPO's group-relative advantage
import numpy as np

def dpo_loss(logp_chosen, logp_rejected, ref_chosen, ref_rejected, beta=0.1):
    """-log σ(β[(log π(y_w) - log π_ref(y_w)) - (log π(y_l) - log π_ref(y_l))])"""
    margin = beta * ((logp_chosen - ref_chosen) - (logp_rejected - ref_rejected))
    return float(np.mean(np.log1p(np.exp(-margin))))

ref_w, ref_l = np.array([-12.0, -20.0]), np.array([-11.0, -18.0])     # reference model log-probs
print(f"DPO at start (policy = reference): {dpo_loss(ref_w, ref_l, ref_w, ref_l):.3f}  (= ln 2)")
print(f"DPO after learning to prefer y_w:  {dpo_loss(ref_w + 3, ref_l - 3, ref_w, ref_l):.3f}")

def grpo_advantages(rewards):
    """No critic network: each answer is scored against the other answers to the SAME prompt."""
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + 1e-6)

# 6 sampled answers to one maths question, verifiable reward: 1 if the final number is right
print("GRPO advantages:", np.round(grpo_advantages([1, 0, 0, 1, 1, 0]), 2))
```

📄 [`code/23-posttraining/c33_post_training.py`](../code/23-posttraining/c33_post_training.py). Output when run:

    DPO at start (policy = reference): 0.693  (= ln 2)
    DPO after learning to prefer y_w:  0.437
    GRPO advantages: [ 1. -1. -1.  1.  1. -1.]

### ⚖️ The trade-off card

**Why this**

Train by example for behaviour, by comparing good and bad answers for preferences, and by checkable rewards where answers can be verified. For most companies, a light adaptation of a strong existing model plus their own documents beats training anything bigger.

**Where it breaks**

- The model learns to please the scoring system rather than to be right.
- It learns to agree with users too readily.
- Narrow training can make it forget general skills.
- Collecting good preference judgements is slow and expensive.

**How you'd know it's getting worse**

- How often the new version beats the old one, judged by people.
- Tests of general skills after each round of training.
- Answers getting steadily longer, a classic sign it's gaming the scoring.

#### ⚙️ The technical version, for the interview

**Why this**

SFT for behaviour, DPO for cheap preference alignment, verifiable-reward RL where answers can be checked. For an enterprise, LoRA on a strong open model plus [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") usually beats training anything bigger.

**Where it breaks**

- [Reward hacking](glossary.md#g-rewardhack "Reward hacking: a system finds a loophole that scores well without doing what was intended. Sycophancy: an assistant learns to agree with users because agreement got rewarded."): the model games the reward model.
- Sycophancy from preference data that rewards agreement.
- A KL penalty set too low lets the model drift off-distribution.
- Preference data is noisy and expensive.
- Forgetting general skills after narrow tuning.

**How you'd know it's getting worse**

- Held-out win-rate against the previous model, judged by humans or a [calibrated](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") [LLM judge](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading.").
- [Regression suites](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.") on general skills.
- KL divergence from the reference.
- Response length creeping up, a classic reward-hacking symptom.

### 🎤 Say it in the room

> "Post-training turns a next-token predictor into an assistant. SFT imitates curated demonstrations. RLHF learns a reward model from human preferences and optimises with PPO under a KL penalty to a reference, which is powerful but needs a reward model, a critic and a lot of tuning. DPO gets most of that from the preference pairs directly with a classification-style loss, no reward model or RL loop. For reasoning, RL with verifiable rewards, often with GRPO, samples a group of answers and uses the group mean as the baseline, so it needs no critic. For enterprise adaptation I'd use LoRA or QLoRA: a few percent of the [parameters](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words."), adapters per task, less forgetting. Watch for reward hacking and sycophancy, and evaluate with win-rates and [regression](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") suites."

### Follow-ups they'll ask

Why the KL penalty?  
Without it, the policy exploits the reward model's blind spots and drifts into gibberish that scores well. KL keeps it near the trusted model.

What's RLAIF?  
RL from AI feedback: a model (often guided by a written constitution) produces the preference [labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") instead of humans. Cheaper, but its biases become your reward.

---
[← Chapter 22](22-rl.md) · [Contents](../README.md#chapters) · [Chapter 24 →](24-agents.md)
