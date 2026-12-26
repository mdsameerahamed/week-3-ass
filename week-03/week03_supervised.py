"""
Week 03 - Supervised Prediction Comparison
Classification: built-in scikit-learn Wine dataset.
Regression: self-created synthetic numeric dataset.
Run: python week03_supervised.py
"""
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

print("WEEK 03 - SUPERVISED PREDICTION COMPARISON")
print("=" * 54)
print("scikit-learn version:", sklearn.__version__)

# -------------------------------------------------------------------
# 1. CLASSIFICATION: Wine dataset
# -------------------------------------------------------------------
wine = load_wine()
X_cls, y_cls = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X_cls, y_cls, test_size=0.25, random_state=RANDOM_STATE, stratify=y_cls
)

classifiers = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
    ),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
class_scores = {}
print("\n1. CLASSIFICATION - BUILT-IN WINE DATASET")
print("Features: 13 measured wine attributes; target: wine class (0, 1, or 2).")
print(f"Rows: {len(y_cls)} | Train: {len(y_train)} | Held-out test: {len(y_test)}")
for name, model in classifiers.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    class_scores[name] = scores.mean()
    print(f"{name}: 5-fold training CV accuracy = {scores.mean():.4f} "
          f"(std={scores.std():.4f})")

best_name = max(class_scores, key=class_scores.get)
best_model = classifiers[best_name]
best_model.fit(X_train, y_train)
test_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)
print(f"Selected using training CV: {best_name}")
print(f"Held-out test accuracy: {test_acc:.4f}")
print("First 5 held-out predictions (actual -> predicted):")
for actual, predicted in list(zip(y_test, test_pred))[:5]:
    print(f"  {int(actual)} -> {int(predicted)}")

# -------------------------------------------------------------------
# 2. REGRESSION: synthetic numeric dataset
# -------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_STATE)
x = np.linspace(0, 10, 40)
noise = rng.normal(0, 1.5, size=x.size)
y = 3.0 + 2.0*x + 0.35*(x**2) + noise
X_reg = x.reshape(-1, 1)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y, test_size=0.25, random_state=RANDOM_STATE
)

regressors = {
    "Dummy mean baseline": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Polynomial Regression (degree=2)": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
    ),
}
reg_results = {}
print("\n2. REGRESSION - SYNTHETIC NUMERIC DATA")
print("Feature: x (synthetic input value); target: y = 3 + 2x + 0.35x^2 + noise.")
print(f"Rows: {len(y)} | Development train: {len(yr_train)} | Held-out test: {len(yr_test)}")
for name, model in regressors.items():
    # Evaluate candidates on the same training-only 5-fold split.
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_mae = -cross_val_score(model, Xr_train, yr_train, cv=kf, scoring="neg_mean_absolute_error").mean()
    model.fit(Xr_train, yr_train)
    pred = model.predict(Xr_test)
    mae = mean_absolute_error(yr_test, pred)
    rmse = np.sqrt(mean_squared_error(yr_test, pred))
    r2 = r2_score(yr_test, pred)
    reg_results[name] = (cv_mae, mae, rmse, r2)
    print(f"{name}: training CV MAE={cv_mae:.4f} | test MAE={mae:.4f} "
          f"| test RMSE={rmse:.4f} | test R2={r2:.4f}")

best_reg_name = min(reg_results, key=lambda n: reg_results[n][0])
print(f"Selected using training CV MAE: {best_reg_name}")

# -------------------------------------------------------------------
# 3. Boundary / regression tests
# -------------------------------------------------------------------
print("\n3. BASIC INPUT / BOUNDARY TESTS")
def safe_predict(model, values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Input must contain at least one sample.")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[1] != 1:
        raise ValueError("Expected one numeric feature per sample.")
    return model.predict(arr)

fitted_poly = regressors["Polynomial Regression (degree=2)"]
for label, values in [
    ("single value", [2.0]),
    ("zero value", [0.0]),
    ("negative value", [-1.0]),
    ("duplicate values", [2.0, 2.0]),
]:
    result = safe_predict(fitted_poly, values)
    print(f"{label}: PASS (predictions={np.round(result, 3).tolist()})")
try:
    safe_predict(fitted_poly, [])
except ValueError as exc:
    print(f"empty input: handled correctly ({exc})")

print("\n4. INTERPRETATION")
print("- Classification predicts a discrete wine category; regression predicts a continuous numeric value.")
print("- Scaling is kept inside each classification pipeline to avoid leaking validation information.")
print("- The wine dataset is a small teaching dataset; its scores do not guarantee real-world performance.")
print("- The regression data are synthetic and generated from a quadratic relationship plus random noise.")
print("- A lower training-CV error guides model selection; the held-out test result is reported separately.")
