# The classical toolkit: regression family, SVM vs KNN, and PCA, all on claims-like data
import numpy as np
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Lasso, LinearRegression, PoissonRegressor, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

rng = np.random.default_rng(27)
# 1. REGRESSION: claim severity. Skewed, positive, a few huge losses.
n = 4_000
X = rng.normal(size=(n, 8))
y = np.exp(7 + 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * X[:, 2] * X[:, 3] + rng.normal(0, 0.4, n))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
models = {"OLS": LinearRegression(), "Ridge (L2)": Ridge(alpha=1.0), "Lasso (L1)": Lasso(alpha=50),
          "Huber (robust)": HuberRegressor(max_iter=500),
          "Poisson GLM, log link": PoissonRegressor(alpha=1e-4, max_iter=1000),
          "Gradient boosting": HistGradientBoostingRegressor(random_state=0)}
for name, m in models.items():
    m = make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
    print(f"{name:<22} MAE £{mean_absolute_error(y_te, m.predict(X_te)):,.0f}")

# 2. SVM vs KNN on a curved boundary (scale first: both are distance/geometry based)
Xm, ym = make_moons(1_000, noise=0.25, random_state=0)
Xa, Xb, ya, yb = train_test_split(Xm, ym, random_state=0)
for name, m in [("linear SVM", SVC(kernel="linear")), ("RBF SVM (kernel trick)", SVC(kernel="rbf", C=1)),
                ("KNN k=1 (memorises)", KNeighborsClassifier(1)), ("KNN k=15", KNeighborsClassifier(15))]:
    m = make_pipeline(StandardScaler(), m).fit(Xa, ya)
    print(f"{name:<24} train {m.score(Xa, ya):.2f}  test {m.score(Xb, yb):.2f}")

# 3. PCA: 384-d "embeddings" that secretly live near a 20-d subspace
Z = rng.normal(size=(2_000, 20)) @ rng.normal(size=(20, 384)) + 0.3 * rng.normal(size=(2_000, 384))
pca = PCA().fit(Z)
k95 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95)) + 1
print(f"PCA: {k95} of 384 components keep 95% of the variance -> {384 / k95:.0f}x smaller vectors")
