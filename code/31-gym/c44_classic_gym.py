# ML coding gym, classic ML: each one short enough to write in an interview, each one tested
import numpy as np
from collections import Counter
rng = np.random.default_rng(44)

def linreg_gd(X, y, lr=0.1, steps=500):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1])
    for _ in range(steps): w -= lr * 2 / len(y) * Xb.T @ (Xb @ w - y)     # ∇MSE
    return w

def logreg_gd(X, y, lr=0.5, steps=2000):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1])
    for _ in range(steps): w -= lr * Xb.T @ (1 / (1 + np.exp(-Xb @ w)) - y) / len(y)   # ∇CE = Xᵀ(p − y)
    return w

def best_split(x, y):
    """Gini impurity split on one feature: try midpoints between sorted unique values."""
    gini = lambda t: 1 - sum((c / len(t)) ** 2 for c in Counter(t).values()) if len(t) else 0
    best = (np.inf, None)
    for thr in (np.unique(x)[:-1] + np.unique(x)[1:]) / 2:
        l, r = y[x <= thr], y[x > thr]
        best = min(best, ((len(l) * gini(l) + len(r) * gini(r)) / len(y), thr))
    return best

def conv2d(img, k):
    """Valid cross-correlation (what deep-learning 'convolution' means)."""
    H, W = img.shape[0] - k.shape[0] + 1, img.shape[1] - k.shape[1] + 1
    return np.array([[np.sum(img[i:i + k.shape[0], j:j + k.shape[1]] * k) for j in range(W)] for i in range(H)])

def perceptron(X, y, epochs=20):                  # y in {-1, +1}
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            if yi * (xi @ w + b) <= 0: w += yi * xi; b += yi   # update only on mistakes
    return w, b

def linear_svm(X, y, lam=0.01, lr=0.01, epochs=200):      # hinge loss + L2, sub-gradient descent
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        m = y * (X @ w + b) < 1                            # points inside the margin
        w -= lr * (lam * w - (y[m, None] * X[m]).sum(0) / len(y)); b -= lr * (-y[m].sum() / len(y))
    return w, b

def multinomial_nb(docs, labels, query, alpha=1.0):
    vocab = sorted({w for d in docs for w in d.split()}); cls = sorted(set(labels)); scores = {}
    for c in cls:
        words = Counter(w for d, l in zip(docs, labels) if l == c for w in d.split())
        total = sum(words.values())
        scores[c] = np.log(labels.count(c) / len(labels)) + sum(          # log prior + log likelihoods
            np.log((words[w] + alpha) / (total + alpha * len(vocab))) for w in query.split() if w in vocab)
    return max(scores, key=scores.get)

def matrix_factorisation(R, k=2, lr=0.02, reg=0.02, epochs=500):
    U, V = rng.normal(0, 0.1, (R.shape[0], k)), rng.normal(0, 0.1, (R.shape[1], k))
    obs = np.argwhere(~np.isnan(R))
    for _ in range(epochs):
        for i, j in obs:
            e = R[i, j] - U[i] @ V[j]
            U[i], V[j] = U[i] + lr * (e * V[j] - reg * U[i]), V[j] + lr * (e * U[i] - reg * V[j])
    return U @ V.T

def boosting_step(y, F, fit_stump, eta=0.1):
    """One gradient-boosting step for squared error: fit the residual, take a small step."""
    residual = y - F                               # = −∂L/∂F for L = ½(y − F)²
    return F + eta * fit_stump(residual)

def standardise(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-12   # statistics from TRAIN only
    return (train - mu) / sd, (test - mu) / sd

def stratified_split(y, test_frac=0.2):
    test = np.concatenate([rng.permutation(np.where(y == c)[0])[: int(round(test_frac * np.sum(y == c)))] for c in np.unique(y)])
    return np.setdiff1d(np.arange(len(y)), test), test

def macro_f1(y, p):
    f1s = []
    for c in np.unique(y):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))                    # every class counts equally, however rare

# ---- tests
X = rng.normal(size=(200, 2)); y_lin = 3 + 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.1, 200)
assert np.allclose(linreg_gd(X, y_lin), [3, 2, -1], atol=0.05)
y_bin = (X[:, 0] + X[:, 1] > 0).astype(float); w = logreg_gd(X, y_bin)
assert np.mean(((np.c_[np.ones(200), X] @ w) > 0) == y_bin) > 0.95
assert abs(best_split(np.array([1, 2, 3, 10, 11, 12.]), np.array([0, 0, 0, 1, 1, 1]))[1] - 6.5) < 1e-9
assert conv2d(np.arange(16.).reshape(4, 4), np.array([[1, 0], [0, -1]])).tolist() == [[-5.0] * 3] * 3
ys = np.where(y_bin > 0, 1, -1); w, b = perceptron(X, ys); assert np.mean(np.sign(X @ w + b) == ys) > 0.95
w, b = linear_svm(X, ys); assert np.mean(np.sign(X @ w + b) == ys) > 0.95
assert multinomial_nb(["water leak ceiling", "burst pipe water", "kitchen fire smoke", "fire alarm smoke"],
                      ["water", "water", "fire", "fire"], "smoke in kitchen") == "fire"
R = np.array([[5, 4, np.nan], [4, np.nan, 1], [np.nan, 1, 5.]]); P = matrix_factorisation(R)
assert np.nanmax(np.abs(P - R)) < 0.5
F = boosting_step(np.array([1., 2, 3]), np.zeros(3), lambda r: r); assert np.allclose(F, [0.1, 0.2, 0.3])
a, b2 = standardise(np.array([[1.], [3.]]), np.array([[5.]])); assert np.isclose(b2[0, 0], 3.0)
tr, te = stratified_split(np.array([0] * 90 + [1] * 10)); assert np.sum(np.isin(te, range(90, 100))) == 2
assert abs(macro_f1(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0])) - 3 / 7) < 1e-9
print("classic gym: 13 implementations, all tests pass")
