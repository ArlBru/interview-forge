[← Chapter 1](01-pipeline.md) · [Contents](../README.md#chapters) · [Chapter 3 →](03-loss.md)

# Chapter 2 · The model that aced the past and failed the future

*Asked in: AI Eng · Round 1 · Q1 · Apple · R1 · Q3 · Core-18 · Q4 · Core-18 · Q5*

> Explain the bias-variance tradeoff. How do you identify and address [overfitting](glossary.md#g-overfitting "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.") and underfitting?

> How would you identify and fix overfitting in a production ML model?

> **📁 The case file · Chapter 2** · claims stage: **Triage**
>
> **The business problem:** The first model scored 99.6% on last year's claims but performed badly on this month's.
>
> **What this chapter builds:** A way to tell whether a model has learned real warning signs or has simply memorised past cases, and how to adjust it so it works on claims it has never seen.
>
> **Goes in → comes out:** A model that memorises the past → a model that works on new claims
>
> **Why it matters to Bernoulli Re:** A model that only looks good on old data gives false confidence and poor decisions.
>
> **Next:** Chapter 3: making the model learn from its worst mistakes.
>
> **My update for the tech lead, in plain language:** *The first model was memorising history rather than learning. I've switched to testing on a later period than it was trained on, and limited how complex the model can get. I'll know it's working if its scores on new data stay close to its scores on old data; a big gap means it's memorising again.*

New words in this chapter, explained in the glossary:[Overfitting (memorising)](glossary.md#g-overfitting)[Decision trees, random forests and gradient boosting](glossary.md#g-trees)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Bias and variance](glossary.md#g-biasvar)[Retraining](glossary.md#g-retrain)[Loss function (scoring the model's mistakes)](glossary.md#g-loss)[Training, validation and test data](glossary.md#g-split)[Feature](glossary.md#g-feature)[Regularisation](glossary.md#g-regularisation)[Logistic regression, ridge and lasso](glossary.md#g-lr)[Dropout, label smoothing and normalisation](glossary.md#g-dropout)[Early stopping](glossary.md#g-earlystop)[Bagging, leaves, splits and Gini](glossary.md#g-bagging)[Double descent](glossary.md#g-doubledescent)[Classification and regression](glossary.md#g-classreg)[Cross-validation](glossary.md#g-crossval)[Training, gradient and backpropagation](glossary.md#g-gradient)[Neural network](glossary.md#g-neural)[Learning rate, epoch, optimiser (SGD, Adam)](glossary.md#g-optimiser)

Our first triage model was a single deep [decision tree](glossary.md#g-trees "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes."). Training [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") was 99.6%. On next month's claims it fell apart. It hadn't learned what suspicious looks like. It had memorised which claim IDs were suspicious last year, like a student who learns the past papers instead of the subject.

![Procrustes' bed and Funes the Memorious](../art/bias.svg)

> **The muse: Procrustes' bed and Funes the Memorious.** Two characters, two failures. In Greek myth, Procrustes forced every traveller to fit his iron bed, stretching the short and cutting the tall: one shape imposed on everything, which is **bias**. In a Borges story, Ireneo Funes remembers every leaf of every tree, exactly as it was each time he saw it, and so can never think about "a tree" at all. He has perfect recall and no abstraction, which is **variance**.
>
> **The bridge.** The model you want sits between them. It forgets the noise, the leaf-by-leaf detail, but doesn't hack the data to fit a prejudice. Regularisation is the deliberate act of forgetting.

### The maths

> **💡 In plain words**
>
> Imagine training the same kind of model many times, each time on a slightly different sample of history. Its total error splits into three parts, and the formula is just that sentence written in symbols.
>
> **Bias²**: how wrong the model is *on average*. A model that's too simple, like a straight line drawn through a wave, is consistently wrong. **[Variance](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.")**: how much the model's answers *jump around* from one training sample to the next. A model that's too flexible fits the noise, so each sample gives a different wiggle. **Irreducible noise (σ²)**: randomness no model could ever predict.
>
> The key point: with a fixed amount of data, making a model more flexible lowers bias but raises variance. Good modelling is finding the sweet spot. Rosa's "always bake 100 loaves" is all bias; her nephew's rule that changes with every rainy Tuesday is all variance.

Imagine [retraining](glossary.md#g-retrain "Training a model again on more recent data so it keeps up with a changing world.") your model on many different training sets drawn from the same world. At a point x, the expected squared error splits exactly into three parts:

    E[(y − f̂(x))²] = (E[f̂(x)] − f(x))² + E[(f̂(x) − E[f̂(x)])²] + σ²

*bias² (wrong on average) + variance (unstable across training sets) + irreducible noise*

**Bias** is a model too simple to represent the truth: a straight line through a wave. **Variance** is a model so flexible it fits the noise, so every new sample gives a different wiggle. You can't drive both to zero with a fixed amount of data. Extra flexibility buys lower bias with higher variance. The idea was made famous by Geman, Bienenstock and Doursat in 1992.

> 🎛️ **Interactive figure:** Drag the polynomial degree and watch train and test error separate. Open it on the [course site](https://YOUR-USERNAME.github.io/interview-forge/#bias).

### Diagnose, then treat

> **💡 In plain words**
>
> This table is a doctor's chart: read the symptom, get the diagnosis and the treatment.
>
> If the model does badly even on the data it learned from, it's too simple (high bias): give it more capacity or better inputs. If it does well on its own [training data](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).") but much worse on new data, it's memorising (high variance): give it more data, or restrain it.
>
> The bottom two rows answer a practical budget question: **will collecting more data help?** Plot the model's error against how much data it was trained on (a *learning curve*). If the error on new data is still falling as data grows, more data will pay off. If both lines have flattened out and are still high, more data won't help, so change the model or the inputs instead.

| Symptom                                       | Diagnosis              | Treatment                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
|-----------------------------------------------|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| High train error, validation close to it      | Underfitting (bias)    | More capacity, better [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features."), less [regularisation](glossary.md#g-regularisation "Deliberately limiting how complicated a model can become, so it learns general patterns rather than noise."), train longer, boosting                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Low train error, much higher validation error | Overfitting (variance) | More data, regularisation ([L1](glossary.md#g-lr "Logistic regression is the classic simple model for yes/no outcomes. Ridge (L2) and lasso (L1) are versions that penalise large weights to avoid overfitting; lasso can switch unhelpful features off entirely. Huber is a version that isn't thrown by extreme values.")/L2, [dropout](glossary.md#g-dropout "Techniques that make neural networks train more steadily and generalise better. Dropout randomly switches off parts of the network during training. Label smoothing stops the model being 100% certain. Normalisation keeps the numbers inside each layer in a stable range.")), simpler model, [early stopping](glossary.md#g-earlystop "Stopping training when performance on the validation data stops improving, before the model starts memorising."), [bagging](glossary.md#g-bagging "Inside tree models: each split asks one yes/no question; a leaf is the final answer at the end of a branch. Gini and information gain measure how well a split separates the cases. Bagging trains each tree on a random resample of the data, which is how a random forest is built."), augmentation |
| Validation curve still falling as data grows  | Variance-limited       | Collecting data will pay off                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Both curves flat and high as data grows       | Bias-limited           | More data won't help. Change the model or the features.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |

Your main tool is the **learning curve**: train and validation error plotted against training-set size, alongside the **validation curve** against a complexity knob.

### The code: measuring bias² and variance directly

```python
# Chapter 2: measure bias² and variance directly, by re-drawing the world 300 times
import warnings
import numpy as np
warnings.simplefilter("ignore", np.exceptions.RankWarning)
rng = np.random.default_rng(0)
truth = lambda x: np.sin(2 * np.pi * x)
x_test = np.linspace(0.05, 0.95, 60)

def decompose(degree, n_sets=300, n=40, noise=0.3):
    preds = np.empty((n_sets, x_test.size))
    for i in range(n_sets):                      # a fresh training set each time
        x = rng.uniform(0, 1, n)
        y = truth(x) + rng.normal(0, noise, n)
        preds[i] = np.polyval(np.polyfit(x, y, degree), x_test)
    bias2 = np.mean((preds.mean(0) - truth(x_test)) ** 2)
    var = np.mean(preds.var(0))
    return bias2, var, noise ** 2

print("degree   bias²   variance   noise   expected test MSE")
for d in [1, 3, 5, 9, 11]:
    b, v, s = decompose(d)
    print(f"{d:>4}   {b:7.3f}  {v:8.3f}   {s:5.2f}   {b + v + s:8.3f}")
```

📄 [`code/02-bias/c02_bias_variance.py`](../code/02-bias/c02_bias_variance.py). Output when run:

    degree   bias²   variance   noise   expected test MSE
       1     0.154     0.015    0.09      0.259
       3     0.003     0.009    0.09      0.102
       5     0.000     0.016    0.09      0.106
       9     0.001     0.142    0.09      0.232
      11     0.002     0.381    0.09      0.473

### ⚖️ The trade-off card

**Why this**

Knowing whether a model is too simple or is memorising tells you what to fix: give it more capacity, or give it more data and limit its complexity. Without that, tuning is guesswork.

**Where it breaks**

- Very large AI models don't always follow this textbook pattern.
- The neat mathematical version only applies to some kinds of prediction.

**How you'd know it's getting worse**

- The gap between results on training data and on new data grows with each retrain.
- Performance drops each new month while the historical test still looks good.
- Results vary a lot when the same model is trained several times.

#### ⚙️ The technical version, for the interview

**Why this**

The decomposition tells you which lever to pull: capacity for bias, data or regularisation for variance. Without it, tuning is guesswork.

**Where it breaks**

- Very over-parameterised deep networks can show "[double descent](glossary.md#g-doubledescent "A surprising pattern in very large models: as they grow past the point of perfectly fitting the training data, test error can start falling again, breaking the usual 'too complex means overfitting' rule.")", where test error falls again past the interpolation point, so the classic U is not universal.
- The clean formula is for squared error. [Classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).") losses decompose less neatly.

**How you'd know it's getting worse**

- A growing train/validation gap across retrains.
- Performance that drops on each new month versus a stable backtest.
- High variance of the metric across seeds or [folds](glossary.md#g-crossval "Testing a model several times on different slices of the data and averaging, so one lucky or unlucky slice doesn't decide the result.").

### 🎤 Say it in the room

> "Expected error splits into bias squared, variance and irreducible noise. Bias means the model is systematically wrong because it's too simple. Variance means it's unstable because it fits the noise. I diagnose with learning curves. If train and validation error are both high and close together, it's bias, so I add capacity or features. If train is low and validation is much higher, it's variance, so I add data, regularise, simplify, stop early or bag. Bagging cuts variance and boosting cuts bias, which is why random forests and [gradient](glossary.md#g-gradient "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.") boosting fail in opposite ways. One caveat: huge [neural networks](glossary.md#g-neural "A model made of many layers of simple calculations, loosely inspired by the brain. Each layer transforms its inputs a little, and together they can learn very complex patterns.") can show double descent, so I trust validation curves over the textbook U."

### Follow-ups they'll ask

Does more data fix underfitting?  
No. More data reduces variance. A biased model fits a million rows just as badly as a thousand.

Where does regularisation sit in this picture?  
It deliberately adds a little bias to remove a lot of variance. The penalty λ is the dial between the two.

What's double descent?  
As capacity passes the point where the model can interpolate the training data, test error can peak and then fall again. Implicit regularisation from [SGD](glossary.md#g-optimiser "Training adjusts a model in small steps. The learning rate is the size of each step. An epoch is one full pass through the training data. An optimiser (SGD, Adam) is the method that decides each step.") and from choosing the minimum-norm solution are part of the explanation.

---
[← Chapter 1](01-pipeline.md) · [Contents](../README.md#chapters) · [Chapter 3 →](03-loss.md)
