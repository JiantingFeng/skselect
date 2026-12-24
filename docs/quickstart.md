# Quickstart

[中文入门](quickstart_zh.md)

Each example runs independently. The first three need only the core installation. The remaining recipes identify the extras they use.

<a id="install"></a>

## Install the package

**From a private release.** Sign in to GitHub, open the repository's Releases tab and download the wheel. In a Python 3.12+ environment, install it with `python -m pip install ./skselect-0.1.0-py3-none-any.whl`. The separate `skselect-docs.zip` contains the offline site.

**From source.** Run the following commands in the project root.

```bash
uv sync --locked --no-dev
uv run --no-sync python
```

To run every recipe, replace the first command with `uv sync --locked --all-extras --no-dev`. In an existing environment use `python -m pip install .` or `python -m pip install '.[xgboost,lightgbm,dataframes,plotting]'`.

| Extra | When to install it |
| --- | --- |
| `xgboost` or `lightgbm` | Use that backend or native TreeSHAP |
| `dataframes` | Select columns in pandas and Polars tables |
| `plotting` | Call `plot_importance()` |

<a id="select"></a>

## 1. Reuse a selection on new rows

Set `return_selector=True` to keep the fitted selector. Use `transform` on held-out rows. This example explicitly requests regression because the diabetes dataset has integer-valued responses that could be interpreted as class labels.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from skselect import select_features

X, y = load_diabetes(return_X_y=True)
train, test, y_train, y_test = train_test_split(X, y, random_state=7)
train_kept, sel = select_features(
    train, y_train, "gain", task="regression", backend="sklearn",
    random_state=7, return_selector=True
)
test_kept = sel.transform(test)
assert train_kept.shape[1] == test_kept.shape[1] == sel.n_features_selected_
print(sel.selected_features_, sel.get_support(indices=True))
```

When no estimator is supplied, `backend="auto"` tries XGBoost, LightGBM and then scikit-learn's histogram gradient boosting estimator, in that order. Pin the backend, seed and data split when comparing runs.

<a id="pipeline"></a>

## 2. Select within each fold

The selector and final model can use different estimators. Here a ridge classifier ranks columns, and a separate pipeline standardizes the retained columns before logistic regression. The selector clones the ranking estimator.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import make_selection_pipeline

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe = make_selection_pipeline(
    model, method="gain", selector_estimator=RidgeClassifier(), random_state=7
)
auc = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc", error_score="raise")
print(auc)
grid = GridSearchCV(
    pipe,
    {"select__max_features": [5, 10], "model__logisticregression__class_weight": [None, "balanced"]},
    cv=3, scoring="roc_auc", error_score="raise",
).fit(X, y)
print(grid.best_estimator_.named_steps["select"].selected_features_)
```

Use the `select__` and `model__` prefixes for tuning. Reserve a test set or outer cross-validation loop to evaluate the chosen configuration. The pipeline keeps at least one column by default, which can add a feature that failed the statistical cutoff.

<a id="validation"></a>

## 3. Measure a score drop on validation data

`permutation` needs an explicit validation set. Higher scores must mean better predictions. Use a scorer name such as `"roc_auc"`, `"neg_log_loss"` or `"neg_root_mean_squared_error"`. To specify prediction type or loss direction, pass a scorer built with `make_scorer`.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import train_test_split
from skselect import FeatureSelector

X, y = load_diabetes(return_X_y=True)
Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.3, random_state=11)
sel = FeatureSelector(
    Ridge(), method="permutation", n_repeats=10,
    scoring=make_scorer(mean_absolute_error, greater_is_better=False),
    random_state=11,
).fit(Xt, yt, X_val=Xv, y_val=yv)
print(sel.importances_, sel.importances_std_)
```

The validation rows have influenced selection. Keep them separate from the final test set. Never pass the same validation rows to every outer fold. The [method guide](methods.md#permutation) explains how the score affects the uncertainty calculation.

<a id="correlated"></a>

## 4. Compare correlated features

Requires `xgboost`. Six columns generate the response, six mimic those signals and the remaining eighteen are noise. Compare CPI and Knockoff+ using the same training rows.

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

## 5. Preserve named columns and categories

Requires `dataframes`. The selector stores training names and category mappings. Even if new columns arrive in another order, the output follows training order. A Polars `LazyFrame` is collected before fitting or transforming.

```python
import numpy as np
import pandas as pd
import polars as pl
from skselect import FeatureSelector

rng = np.random.default_rng(42)
x = rng.normal(size=300)
data = {"signal": x, "group": ["north", "south", "east"] * 100,
        "other": np.where(x > 1, np.nan, rng.normal(size=300))}
y = x + rng.normal(scale=0.2, size=300)
for frame in (pd.DataFrame(data), pl.DataFrame(data)):
    sel = FeatureSelector(
        method="gain", backend="sklearn", preserve_dataframe=True,
        min_features_to_select=1, random_state=42,
    ).fit(frame, y)
    out = sel.transform(frame[["other", "group", "signal"]])
    assert list(out.columns) == sel.selected_features_
    print(type(out).__name__, list(out.columns))
```

Preserving the original frame also preserves its category values and missing entries. Encoded numeric output represents unknown categories as `NaN`. If the final model needs imputation or encoding, add it to the prediction pipeline. For mixed NumPy arrays pass explicit types such as `feature_types=["q", "c", "q"]`.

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
print("Columns changed by count constraints", (sel.raw_support_ != sel.get_support()).nonzero()[0])
ax = sel.plot_importance(top_n=8)
ax.figure.savefig("importance.png", dpi=150, bbox_inches="tight")
```

Download the [end-to-end example](../examples/quickstart_demo.py) or continue to the [API reference](api_reference.md) and [method guide](methods.md).
