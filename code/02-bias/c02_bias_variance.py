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
