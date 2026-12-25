# Quickstart

[中文入门](quickstart_zh.md)

If you already have a train/test split, [fit a selector once](#select). If you're choosing how many features to keep, [tune the limit inside cross-validation](#pipeline). To see what a model loses when you shuffle a feature, [measure the change on validation data](#validation).

Each example runs independently. The first three need only the core installation.

<a id="install"></a>

## Install the package

In a Python 3.12+ environment, install [skselect from PyPI](https://pypi.org/project/skselect/).

```bash
python -m pip install skselect
```

For all seven recipes, install the optional dependencies.

```bash
python -m pip install "skselect[xgboost,lightgbm,dataframes,plotting]"
```

The [GitHub release](https://github.com/JiantingFeng/skselect/releases/latest) includes a wheel, source archive and offline guide. Extract `skselect-docs.zip` and open `index.html` to read the guide without a connection.

| Extra | When to install it |
| --- | --- |
| `xgboost` or `lightgbm` | Use that backend or native TreeSHAP |
| `dataframes` | Select columns in pandas and Polars tables |
| `plotting` | Call `plot_importance()` |

<a id="select"></a>

## 1. Reuse a selection on new rows

Which of ten baseline measurements should a regression model use? Fit `select_features` on the training rows and keep the fitted selector with `return_selector=True`. The diabetes dataset has a numeric outcome recorded as whole numbers. Use `task="regression"` so the selector treats it as a continuous target.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from skselect import select_features

data = load_diabetes(scaled=False)
train, test, y_train, _ = train_test_split(
    data.data, data.target, random_state=7
)
train_small, selector = select_features(
    train, y_train, method="gain", backend="sklearn",
    task="regression", random_state=7, return_selector=True,
)
test_small = selector.transform(test)
print(selector.get_feature_names_out(data.feature_names).tolist())
print(train_small.shape, test_small.shape)
```

```text
['bmi', 'bp', 's5']
(331, 3) (111, 3)
```

The selector keeps the same three columns in training and test data. For a NumPy array, `get_feature_names_out` maps positions back to the names you provide. For a [named table](#frames), use `selector.selected_features_` directly.

Setting `backend="sklearn"` makes this example independent of installed extras. Without an explicit estimator, `backend="auto"` tries XGBoost, LightGBM and then scikit-learn's histogram gradient booster, in that order.

<a id="pipeline"></a>

## 2. Tune the number of inputs inside cross-validation

Should a classifier use up to three or up to five measurements? A ridge classifier ranks the columns. The prediction step standardizes the retained columns and fits logistic regression. Use `select__` to tune the selector and `model__` to tune the predictor.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import make_selection_pipeline

data = load_breast_cancer()
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe = make_selection_pipeline(
    model, method="gain", selector_estimator=RidgeClassifier(), random_state=7
)
params = {
    "select__max_features": [3, 5],
    "model__logisticregression__class_weight": [None, "balanced"],
}
search = GridSearchCV(
    pipe, params, cv=3, scoring="roc_auc", error_score="raise"
)
scores = cross_val_score(
    search, data.data, data.target, cv=5,
    scoring="roc_auc", error_score="raise",
)
print("Mean outer ROC AUC", scores.mean().round(3))

search.fit(data.data, data.target)
selector = search.best_estimator_.named_steps["select"]
print(", ".join(selector.get_feature_names_out(data.feature_names)))
```

The three inner folds choose the feature limit and class weights. The five outer folds estimate how well that tuning procedure predicts new cases. The final `search.fit` repeats the search on all available rows to get a model for future use. Its selected columns can differ from those in any one outer fold.

The pipeline keeps at least one column by default. Compare `selector.raw_support_` with `selector.get_support()` to see whether a count limit changed the selection.

<a id="validation"></a>

## 3. Measure how much a feature affects prediction error

Which measurement would hurt predictions most if its values were shuffled? `permutation` measures the score drop on an explicit validation set. Here we use mean absolute error (MAE). Setting `greater_is_better=False` makes the score negative MAE, so a positive importance is an increase in error.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import FeatureSelector

data = load_diabetes(scaled=False)
train, valid, y_train, y_valid = train_test_split(
    data.data, data.target, test_size=0.3, random_state=11
)
selector = FeatureSelector(
    make_pipeline(StandardScaler(), Ridge()),
    method="permutation", task="regression", n_repeats=10,
    scoring=make_scorer(mean_absolute_error, greater_is_better=False),
    random_state=11,
).fit(train, y_train, X_val=valid, y_val=y_valid)

j = selector.importances_.argmax()
print(data.feature_names[j], f"{selector.importances_[j]:.2f}")
```

```text
bmi 12.95
```

Shuffling `bmi` increased MAE by 12.95 outcome units on average over ten shuffles. Use `selector.importances_std_[j]` to see how much the result varied across shuffles. For other metrics, pass a scorer name such as `"roc_auc"` or `"neg_root_mean_squared_error"`.

The validation rows influenced selection. Keep a separate test set for final evaluation, and give each outer fold its own validation split. See [permutation importance](methods.md#permutation) for details on scoring and uncertainty.

<a id="correlated"></a>

## 4. Compare correlated features

Requires `xgboost`. Six columns generate the response, six mimic those signals and the remaining eighteen are noise. Compare conditional permutation importance (CPI) and Knockoff+ using the same training rows. For a smaller example without XGBoost, try the [two temperature readings](index.md#correlated).

```python
from skselect import XGBFeatureSelector, make_collinear_synthetic

X, y, meta = make_collinear_synthetic(
    n_samples=1000, n_features=30, n_informative=6,
    n_redundant_collinear=6, rho=0.95, random_state=42,
)
for method in ("cpi", "knockoffs"):
    sel = XGBFeatureSelector(method=method, fdr=0.10, random_state=42)
    sel.fit(X[:750], y[:750], X_val=X[750:], y_val=y[750:])
    chosen = sel.get_support(indices=True)
    print(method, [(j, meta["feature_roles"][j]) for j in chosen])
```

CPI evaluates held-out losses. Knockoffs uses only the training rows and may return an empty selection. With `knockoff_offset=1` and `fdr=0.10`, any nonempty discovery set must contain at least ten columns. This bound concerns discoveries, including false positives.

<a id="frames"></a>

## 5. Handle reordered columns in a new batch

Requires `dataframes`. A courier estimates delivery fees from past orders. Distance and service level determine the simulated fee. Weight is unrelated. The next batch puts weight first and has one missing distance.

```python
import numpy as np
import pandas as pd
import polars as pl
from skselect import FeatureSelector

rng = np.random.default_rng(42)
km = rng.uniform(1, 50, 300)
service = np.tile(["standard", "express"], 150)
orders = {"km": km, "service": service, "kg": rng.uniform(0.1, 5, 300)}
fee = 5 + 0.2 * km + 6 * (service == "express") + rng.normal(0, 0.5, 300)
incoming = {
    "kg": [1.2, 3.5], "service": ["express", "standard"], "km": [4.2, np.nan]
}

for Frame in (pd.DataFrame, pl.DataFrame):
    selector = FeatureSelector(
        method="gain", backend="sklearn",
        preserve_dataframe=True, random_state=42,
    ).fit(Frame(orders), fee)
    kept = selector.transform(Frame(incoming))
    assert list(kept.columns) == selector.selected_features_
    print(kept)
```

Both tables retain `km` and `service` in training order. With `preserve_dataframe=True`, the original service labels and the missing distance pass through unchanged. Add imputation or encoding to the prediction pipeline if the final model needs it.

With numeric output, unknown categories become `NaN`. For mixed NumPy arrays, pass types such as `feature_types=["q", "c", "q"]`. The selector collects a Polars `LazyFrame` before fitting or transforming.

<a id="stages"></a>

## 6. Combine two backends

Requires `xgboost` and `lightgbm`. LightGBM first keeps about 35% of the columns. XGBoost then measures their conditional importance. The last 300 rows are reserved for CPI and never enter the gain ranking.

```python
from skselect import TwoStageFeatureSelector, make_collinear_synthetic

X, y, _ = make_collinear_synthetic(n_features=100, random_state=8)
sel = TwoStageFeatureSelector(
    stage1_method="gain", stage1_backend="lightgbm", stage1_keep_ratio=0.35,
    stage2_method="cpi", stage2_backend="xgboost",
    stage2_params={"fdr": 0.10}, random_state=8,
).fit(X[:-300], y[:-300], X_val=X[-300:], y_val=y[-300:])
print(sel.stage1_support_.sum(), sel.n_features_selected_)
assert not (sel.get_support() & ~sel.stage1_support_).any()
```

If the second method is Knockoffs and there are at least 300 training rows, `sample_split="auto"` gives roughly 35% of the rows to stage one and 65% to stage two. This split is independent of `stage1_keep_ratio`, which counts columns.

<a id="report"></a>

## 7. Inspect and plot the result

Plotting requires `plotting`. Both `summary()` and `report()` work without pandas. The last line writes a PNG in the current directory.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from skselect import FeatureSelector

X, y = load_diabetes(return_X_y=True)
sel = FeatureSelector(Ridge(), method="gain", max_features=3).fit(X, y)
print(sel.report(top_n=5))
print(sel.summary())
changed = sel.raw_support_ != sel.get_support()
print("Columns changed by count limits", changed.nonzero()[0])
ax = sel.plot_importance(top_n=8)
ax.figure.savefig("importance.png", dpi=150, bbox_inches="tight")
```

Download the [end-to-end example](../examples/quickstart_demo.py) or continue to the [API reference](api_reference.md) and [method guide](methods.md).
