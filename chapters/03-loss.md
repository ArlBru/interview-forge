[← Chapter 2](02-bias.md) · [Contents](../README.md#chapters) · [Chapter 4 →](04-classical.md)

# Chapter 3 · Why the confidently wrong model stopped learning

*Asked in: AI Eng · Round 1 · Q3 · Core-18 · Q9 · Core-18 · Q10 · Core-18 · Q11*

> What is the difference between [cross-entropy](glossary.md#g-loss "The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller.") loss and mean squared error? What happens if you use MSE for a [classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") problem?

> What is a [neural network](glossary.md#g-neural "A model made of many layers of simple calculations, loosely inspired by the brain. Each layer transforms its inputs a little, and together they can learn very complex patterns."), and what do its layers do? What is [gradient](glossary.md#g-gradient "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.") descent, and how does the [learning rate](glossary.md#g-optimiser "Training adjusts a model in small steps. The learning rate is the size of each step. An epoch is one full pass through the training data. An optimiser (SGD, Adam) is the method that decides each step.") affect training? What is the difference between an epoch, a [batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") and an iteration?

> **📁 The case file · Chapter 3** · claims stage: **Triage**
>
> **The business problem:** The model was barely learning from its most expensive errors: claims it was sure were fine that turned out to involve overpayment or fraud.
>
> **What this chapter builds:** The right way of scoring the model's mistakes during training, so that confident wrong answers count heavily and get corrected first.
>
> **Goes in → comes out:** Claim details plus known outcomes → a model that learns most from its costliest misses
>
> **Why it matters to Bernoulli Re:** The errors that cost the most money are the ones the model fixes first.
>
> **Next:** Chapter 4: the actuaries' established methods.
>
> **My update for the tech lead, in plain language:** *I changed how the model is penalised for mistakes, so a confident wrong answer about a claim costs it far more than an unsure one. This is the standard choice for yes/no predictions; the alternative we started with barely learned from the worst errors. The risk is low. I'll keep an eye on whether its probabilities stay realistic.*

New words in this chapter, explained in the glossary:[Loss function (scoring the model's mistakes)](glossary.md#g-loss)[Classification and regression](glossary.md#g-classreg)[Neural network](glossary.md#g-neural)[Training, gradient and backpropagation](glossary.md#g-gradient)[Learning rate, epoch, optimiser (SGD, Adam)](glossary.md#g-optimiser)[Batching](glossary.md#g-batching)[Gaussian, Poisson and Bernoulli distributions](glossary.md#g-distributions)[Scaling, normalising, encoding and imputation](glossary.md#g-preprocessing)[Label (outcome)](glossary.md#g-label)[Softmax, sigmoid and logits](glossary.md#g-softmax)[Logistic regression, ridge and lasso](glossary.md#g-lr)[Attention heads, layers and parameters](glossary.md#g-multihead)[KL divergence (KL penalty)](glossary.md#g-kl)[Activation function (ReLU) and residual connections](glossary.md#g-activation)[Training, validation and test data](glossary.md#g-split)[Feature](glossary.md#g-feature)[Vanishing and exploding gradients, numerical stability](glossary.md#g-vanishing)[Caching](glossary.md#g-cache)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Machine learning, AI and deep learning](glossary.md#g-ml)[Cosine similarity and dot product](glossary.md#g-cosine)[Transformer and attention](glossary.md#g-transformer)[Likelihood, MLE and MAP](glossary.md#g-likelihood)[Dropout, label smoothing and normalisation](glossary.md#g-dropout)[Class imbalance (rare events)](glossary.md#g-imbalance)[Oversampling (SMOTE), class weights and focal loss](glossary.md#g-smote)[Calibration](glossary.md#g-calibration)[Drift](glossary.md#g-drift)[Brier score and reliability diagram](glossary.md#g-brier)[Quantisation and distillation](glossary.md#g-quantisation)[Outliers, z-score and IQR](glossary.md#g-outliers)

A colleague trained a neural triage model with MSE because "a loss is a loss". It plateaued, and it plateaued worst on exactly the claims it got confidently wrong: genuine leakage scored at p = 0.01. Those were the claims we most needed it to learn from.

![Icarus and the price of confidence](../art/loss.svg)

> **The muse: Icarus and the price of confidence.** Icarus flew on wings of feather and wax, ignored his father's warning, climbed towards the sun, and fell into the sea. The higher he climbed, the further he fell. That's cross-entropy's whole personality. Be confidently wrong, with p near 0 for the truth, and −log p sends you plunging, with no bottom to the drop.
>
> **The bridge.** MSE puts a net under Icarus: the worst penalty is 1, so a confidently wrong model barely feels the fall and learns little from it. Cross-entropy lets the fall be as long as the arrogance deserves, and that steep slope is the gradient that teaches.

### The maths

> **💡 In plain words**
>
> Two ways of scoring a model's mistakes. **MSE** (mean squared error) takes each gap between prediction and truth, squares it and averages. **Cross-entropy (CE)** looks at the probability the model gave to what actually happened, and charges minus the logarithm of it: small if the model gave the truth a high probability, enormous if it gave it nearly zero.
>
> The second formula compares how strongly each score pushes the model to correct itself. For cross-entropy, the push is simply "prediction minus truth". For MSE, the same push is multiplied by an extra factor that shrinks towards zero whenever the model is very confident, *including when it's confidently wrong*.
>
> The worked numbers make it concrete. The truth is "yes", the model said 0.1%. Cross-entropy pushes back with a strength of nearly 1; MSE with 0.002, about five hundred times weaker. So with MSE, the model barely learns from exactly the mistakes that matter most.

    MSE = (1/n) Σ (yᵢ − pᵢ)²   ·   CE = −(1/n) Σ [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)]
     Both are maximum-likelihood losses, for different worlds. MSE is the negative log-likelihood of a Gaussian, so it suits real-valued targets. Cross-entropy is the negative log-likelihood of a Bernoulli (or categorical) outcome, so it suits labels. Now push the gradient back through a sigmoid, p = σ(z):
     ∂CE/∂z = p − y      ∂MSE/∂z = 2(p − y) · p(1 − p)

*The extra factor p(1 − p) goes to zero when the model is confident, including when it is confidently wrong.*

With y = 1 and p = 0.001, cross-entropy sends back a gradient of almost −1: a loud correction. MSE sends back about −0.002, which barely registers. MSE through a sigmoid also makes [logistic regression](glossary.md#g-lr "Logistic regression is the classic simple model for yes/no outcomes. Ridge (L2) and lasso (L1) are versions that penalise large weights to avoid overfitting; lasso can switch unhelpful features off entirely. Huber is a version that isn't thrown by extreme values.")'s loss *non-convex* in the [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words."), while cross-entropy keeps it convex. And MSE's penalty is capped at 1 however wrong you are, while cross-entropy (−log p) is unbounded, which is how it punishes confident mistakes. Cross-entropy also equals the label's entropy plus the [KL divergence](glossary.md#g-kl "A measure of how different two probability distributions are. In post-training, a KL penalty stops the model drifting too far from its original behaviour while learning preferences.") from the truth to your prediction, which ties it back to Shannon's information theory.

> 🎛️ **Interactive figure:** True label y = 1. Slide the predicted probability and compare the two losses.. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#loss).

### Neural networks: layers, epochs, batches and the learning rate

> **💡 In plain words**
>
> A neural network is a stack of simple steps. Each step multiplies its inputs by learned weights, adds them up, then bends the result slightly (the "[non-linearity](glossary.md#g-activation "An activation function adds a bend (non-linearity) after each layer so the network can learn curved, complex patterns; ReLU is the most common. Residual connections let information skip past layers, which makes very deep networks trainable.")"). Without that bend, a hundred stacked steps would be no more powerful than one.
>
> The vocabulary of training, using Rosa's kitchen. The [training data](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") is a pile of 10,000 recipe cards. A **batch** is a handful she reviews before adjusting her technique (256 cards). Each adjustment is an **iteration**. Going through the whole pile once is an **epoch**: 10,000 ÷ 256 ≈ 40 adjustments per epoch.
>
> The **learning rate** is how big each adjustment is. Too small and she improves painfully slowly. Too big and she over-corrects: too much salt today, too little tomorrow, never settling. Small batches give noisier but sometimes healthier adjustments; large batches give smoother ones. In practice the learning rate starts small, rises, then gradually falls.

A **neural network** is a stack of layers, each a linear transformation followed by a non-linearity: h = σ(Wx + b). The **input layer** takes the claim's [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features."). **Hidden layers** learn intermediate representations (combinations like "late report AND high amount"). The **output layer** turns the last representation into a prediction (a sigmoid for P(leakage)). Without the non-linearities, any stack of layers would collapse into a single linear model.

    iterations per epoch = ⌈N / batch size⌉    w ← w − η ∇L_batch

*An **epoch** is one full pass over the training data. A **batch** is the subset of rows used to compute one gradient. An **iteration** is one parameter update. 10,000 claims in batches of 256 gives 40 iterations per epoch.*

**The learning rate η** sets the step size. Too small and training crawls (and can stall on plateaus). Too large and each step overshoots the valley, so the loss oscillates or explodes. Batch size interacts with it: small batches give noisy gradients (a mild regulariser), large batches give smooth ones and usually tolerate a larger learning rate. In practice: warm-up then decay, a learning-rate finder sweep, and watching the loss curve.

```python
# Epochs, batches, iterations, and what the learning rate does to gradient descent
import math
import numpy as np
rng = np.random.default_rng(49)
X = rng.normal(size=(10_000, 5)); w_true = np.array([2.0, -1.0, 0.5, 0.0, 3.0])
y = X @ w_true + rng.normal(0, 0.1, 10_000)

def train(lr, batch_size=256, epochs=5):
    w = np.zeros(5); n = len(y); iters = 0
    for epoch in range(epochs):                              # epoch = one full pass over the data
        order = rng.permutation(n)                           # reshuffle every epoch
        for start in range(0, n, batch_size):                # batch = the rows used for one update
            idx = order[start:start + batch_size]
            grad = 2 * X[idx].T @ (X[idx] @ w - y[idx]) / len(idx)
            w -= lr * grad; iters += 1                       # iteration = one parameter update
            if not np.isfinite(w).all(): return np.inf, iters
    return float(np.mean((X @ w - y) ** 2)), iters

print(f"10,000 rows / batch 256 = {math.ceil(10_000 / 256)} iterations per epoch")
for lr in [0.0005, 0.05, 1.2]:
    mse, iters = train(lr)
    verdict = ("diverged: steps overshoot and grow" if not np.isfinite(mse) or mse > 1e3
               else "too small: still far off" if mse > 1 else "converged")
    print(f"lr {lr:<6} after 5 epochs ({iters} iterations): MSE {mse:.3g}  -> {verdict}")
```

📄 [`code/03-loss/c49_training_loop.py`](../code/03-loss/c49_training_loop.py). Output when run:

    10,000 rows / batch 256 = 40 iterations per epoch
    lr 0.0005 after 5 epochs (200 iterations): MSE 9.42  -> too small: still far off
    lr 0.05   after 5 epochs (200 iterations): MSE 0.01  -> converged
    lr 1.2    after 5 epochs (200 iterations): MSE 8.01e+59  -> diverged: steps overshoot and grow

### Backpropagation: the chain rule, run backwards

> **💡 In plain words**
>
> Training needs to know, for every one of millions of weights, "if I nudge this weight, does the error go up or down, and by how much?". **Backpropagation** answers all of those questions in one backward sweep.
>
> The formula is the chain rule from school calculus: the effect of a weight deep inside the network equals a product of small local effects, passed back layer by layer from the error to that weight. The forward pass computes the prediction and remembers every intermediate value; the backward pass reuses them, so getting every answer costs about the same as one more prediction.
>
> Two failure modes follow. If many of those local effects are small, their product shrinks to nothing and the early layers stop learning (*[vanishing gradients](glossary.md#g-vanishing "Problems in training deep networks. Vanishing gradients: the learning signal shrinks to nothing on its way back through the layers. Exploding: it grows out of control. Numerical stability means calculating in ways that don't break on very large or tiny numbers.")*). If they're large, it explodes. Modern design choices, listed at the end, exist mainly to keep that product healthy.

    ∂L/∂W₁ = ∂L/∂z₂ · ∂z₂/∂a₁ · ∂a₁/∂z₁ · ∂z₁/∂W₁

*A forward pass computes and [caches](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") every intermediate value. The backward pass multiplies local derivatives from the loss back to each weight: one sweep gives every gradient, for roughly the cost of a second forward pass.*

That's why the loss choice matters so much: the very first factor, ∂L/∂z, is p − y for cross-entropy, and everything upstream inherits it. Vanishing gradients happen when many small factors multiply (saturated sigmoids, deep plain RNNs). ReLU, residual connections, normalisation and careful initialisation keep them alive. Exploding gradients are tamed with clipping.

```python
# Backpropagation by hand: a 2-layer network, the chain rule, and a numerical gradient check
import numpy as np
rng = np.random.default_rng(42)
X = rng.normal(size=(64, 3)); y = (X[:, 0] * X[:, 1] > 0).astype(float)    # a non-linear target

W1, b1 = rng.normal(0, 0.5, (3, 8)), np.zeros(8)
W2, b2 = rng.normal(0, 0.5, (8, 1)), np.zeros(1)

def forward(W1, b1, W2, b2):
    z1 = X @ W1 + b1; a1 = np.maximum(z1, 0)                  # linear -> ReLU
    z2 = a1 @ W2 + b2; p = 1 / (1 + np.exp(-z2[:, 0]))         # linear -> sigmoid
    loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return loss, (z1, a1, p)

def backward(cache):
    z1, a1, p = cache
    dz2 = (p - y)[:, None] / len(y)                           # ∂L/∂z2 = p − y  (chapter 3)
    dW2, db2 = a1.T @ dz2, dz2.sum(0)                         # ∂z2/∂W2 = a1
    da1 = dz2 @ W2.T                                          # send the error back through W2
    dz1 = da1 * (z1 > 0)                                      # ReLU passes gradient only where z1 > 0
    return X.T @ dz1, dz1.sum(0), dW2, db2

loss, cache = forward(W1, b1, W2, b2)
dW1 = backward(cache)[0]
eps, i, j = 1e-5, 1, 3                                         # check one weight numerically
Wp, Wm = W1.copy(), W1.copy(); Wp[i, j] += eps; Wm[i, j] -= eps
numeric = (forward(Wp, b1, W2, b2)[0] - forward(Wm, b1, W2, b2)[0]) / (2 * eps)
print(f"gradient check  backprop {dW1[i, j]:.6f}  numeric {numeric:.6f}")

for step in range(2001):                                       # gradient descent
    loss, cache = forward(W1, b1, W2, b2)
    g = backward(cache)
    W1, b1, W2, b2 = (w - 0.5 * gw for w, gw in zip((W1, b1, W2, b2), g))
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss:.3f}  train accuracy {np.mean((cache[2] > 0.5) == y):.2f}")
```

📄 [`code/03-loss/c42_backprop.py`](../code/03-loss/c42_backprop.py). Output when run:

    gradient check  backprop -0.032533  numeric -0.032533
    step    0  loss 0.667  train accuracy 0.58
    step  500  loss 0.028  train accuracy 1.00
    step 1000  loss 0.012  train accuracy 1.00
    step 1500  loss 0.007  train accuracy 1.00
    step 2000  loss 0.005  train accuracy 1.00

### Descending the loss: the optimisers

> **💡 In plain words**
>
> Picture the model's error as a hilly landscape, and training as walking downhill to the lowest valley. The **optimiser** is the walking strategy.
>
> **SGD** takes a step straight downhill each time. **Momentum** keeps some speed from previous steps, like a ball rolling, so it doesn't zigzag on bumpy ground. **Adam** also adjusts the step size separately for each weight, based on how big that weight's recent slopes have been; it's the usual default.
>
> The formulas just write these rules out: θ is the model's weights, η the step size, ∇L the slope, and m and s are Adam's running averages of the slope and its size. The last sentence: the loss decides *where* the valley is; the optimiser decides *how* you walk down it.

    SGD: θ ← θ − η∇L   Momentum: v ← βv + ∇L, θ ← θ − ηv   Adam: m ← β₁m + (1−β₁)g, s ← β₂s + (1−β₂)g², θ ← θ − η m̂ / (√ŝ + ε)

*Momentum smooths noisy gradients like a ball rolling downhill. Adam also scales each parameter's step by its recent gradient size: the default for [deep learning](glossary.md#g-ml "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound."). AdamW decouples weight decay from that scaling.*

The loss decides *where* the valley is. The optimiser decides how you walk down. Pair them with a learning-rate schedule (warm-up, then [cosine](glossary.md#g-cosine "Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated.") decay) and gradient clipping for stable [Transformer](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.") training.

### The code

```python
# Chapter 3: the gradient each loss sends back to the logit z, when the truth is y = 1
import numpy as np
sigmoid = lambda z: 1 / (1 + np.exp(-z))

print("   p     CE loss  CE grad   MSE loss  MSE grad")
for p in [0.001, 0.01, 0.1, 0.5, 0.9, 0.99]:
    ce_loss, ce_grad = -np.log(p), p - 1                  # dL/dz = p - y
    mse_loss = (1 - p) ** 2
    mse_grad = -2 * (1 - p) * p * (1 - p)                 # chain rule through sigmoid
    print(f"{p:6.3f}  {ce_loss:7.3f}  {ce_grad:7.3f}   {mse_loss:7.3f}  {mse_grad:8.4f}")

# Same model, same start, confidently wrong (z = -6). Train each loss for 50 steps.
for name in ["cross-entropy", "mse"]:
    z = -6.0
    for _ in range(50):
        p = sigmoid(z)
        grad = (p - 1) if name == "cross-entropy" else -2 * (1 - p) ** 2 * p
        z -= 1.0 * grad
    print(f"{name:>13}: p(y=1) after 50 steps = {sigmoid(z):.3f}")
```

📄 [`code/03-loss/c03_loss.py`](../code/03-loss/c03_loss.py). Output when run:

       p     CE loss  CE grad   MSE loss  MSE grad
     0.001    6.908   -0.999     0.998   -0.0020
     0.010    4.605   -0.990     0.980   -0.0196
     0.100    2.303   -0.900     0.810   -0.1620
     0.500    0.693   -0.500     0.250   -0.2500
     0.900    0.105   -0.100     0.010   -0.0180
     0.990    0.010   -0.010     0.000   -0.0002
    cross-entropy: p(y=1) after 50 steps = 0.977
              mse: p(y=1) after 50 steps = 0.003

### ⚖️ The trade-off card

**Why this**

This way of scoring mistakes matches yes/no predictions, keeps the model learning from confident errors, and is the standard choice.

**Where it breaks**

- If some past outcomes were recorded wrongly, the model can chase those mistakes, so soften the scoring.
- When the cases we care about are very rare, give them extra weight.
- Calculated carelessly, the score can break numerically; standard tools avoid this.

**How you'd know it's getting worse**

- Training error stops improving while results stay poor.
- The model stops making meaningful adjustments early in training.
- Its stated probabilities stop matching how often things actually happen.

#### ⚙️ The technical version, for the interview

**Why this**

Cross-entropy is the [likelihood](glossary.md#g-likelihood "Likelihood measures how probable the observed data is under a model. Maximum likelihood (MLE) picks the settings that make the data most probable. MAP does the same but also includes a prior belief about sensible settings.") of the labels, keeps gradients alive on confident mistakes and is convex for linear models. It's the default for classification.

**Where it breaks**

- Noisy labels: an unbounded loss chases mislabelled points, so use [label smoothing](glossary.md#g-dropout "Techniques that make neural networks train more steadily and generalise better. Dropout randomly switches off parts of the network during training. Label smoothing stops the model being 100% certain. Normalisation keeps the numbers inside each layer in a stable range.") or a robust loss.
- Heavy [imbalance](glossary.md#g-imbalance "When one outcome is far rarer than the other, which is true of fraud, failures and market shocks."): try [weighted cross-entropy](glossary.md#g-smote "Ways to stop a model ignoring rare cases: create extra synthetic rare examples (SMOTE), give rare cases more weight in training (class weights), or focus training on the hard cases (focal loss).") or focal loss.
- Computing log(σ(z)) by hand is numerically unstable. Use the fused `BCEWithLogitsLoss`.

**How you'd know it's getting worse**

- Training loss flat while accuracy is poor.
- Gradient norms collapsing early.
- [Calibration](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") on a [reliability diagram](glossary.md#g-brier "Ways to check whether probabilities are honest. The Brier score is the average squared gap between predicted probability and what happened. A reliability diagram plots predicted against actual rates.").
- NaN losses, which mean an unstable log.

### 🎤 Say it in the room

> "MSE is the Gaussian likelihood, so it's for continuous targets. Cross-entropy is the Bernoulli or categorical likelihood, so it's for labels. The practical killer is the gradient. Through a sigmoid, cross-entropy's gradient with respect to the logit is simply p minus y. MSE's has an extra p times one-minus-p factor, which vanishes when the model is confidently wrong, exactly when you need the biggest correction. MSE also makes logistic regression non-convex and caps the penalty at 1. So with MSE, training is slow and gets stuck. I would still use MSE on probabilities as an evaluation metric: that's the Brier score, a proper scoring rule for calibration."

### Follow-ups they'll ask

Is MSE ever fine for classification?  
As an evaluation metric (the Brier score), yes. As a training loss it can work with no sigmoid at the end, or in [distillation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.") on logits. It's just usually slower and worse.

What about multi-class?  
Softmax plus categorical cross-entropy, and the gradient is again p − y per class. Use the fused, numerically stable version (log-sum-exp).

Regression with [outliers](glossary.md#g-outliers "Outliers are values far from the rest. A z-score measures how many standard deviations from average a value is; the IQR rule flags values well outside the middle half of the data.")?  
MSE over-weights them. Huber or MAE are more robust, and quantile loss gives you intervals.

---
[← Chapter 2](02-bias.md) · [Contents](../README.md#chapters) · [Chapter 4 →](04-classical.md)
