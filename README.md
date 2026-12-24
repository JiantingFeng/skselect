# ![skselect mark](https://raw.githubusercontent.com/JiantingFeng/skselect/main/assets/icon.svg) skselect

[![PyPI](https://img.shields.io/pypi/v/skselect?logo=pypi&logoColor=white&labelColor=17213f&color=da3d20)](https://pypi.org/project/skselect/)
[![Tested on Python 3.12 to 3.15](https://img.shields.io/badge/Python-3.12%E2%80%933.15-4755ba?logo=python&logoColor=white&labelColor=17213f)](https://github.com/JiantingFeng/skselect/actions/workflows/ci.yml)
[![CI](https://img.shields.io/github/actions/workflow/status/JiantingFeng/skselect/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white&labelColor=17213f&color=4755ba)](https://github.com/JiantingFeng/skselect/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-quickstart-da3d20?logo=githubpages&logoColor=white&labelColor=17213f)](https://jiantingfeng.github.io/skselect/quickstart.html)
[![License](https://img.shields.io/badge/license-Apache--2.0-4755ba?labelColor=17213f)](https://github.com/JiantingFeng/skselect/blob/main/LICENSE)

**Select features inside a scikit-learn pipeline.** Compare correlated columns, choose a subset on validation data, or check which features survive when you shuffle the target. Use scikit-learn alone or bring an XGBoost or LightGBM estimator.

[Documentation](https://jiantingfeng.github.io/skselect/) · [Gain comparison](https://jiantingfeng.github.io/skselect/gain_comparison.html) · [API](https://jiantingfeng.github.io/skselect/api_reference.html) · [Real data](https://jiantingfeng.github.io/skselect/real_data.html) · [For agents](https://jiantingfeng.github.io/skselect/llms.txt) · [中文入门](https://jiantingfeng.github.io/skselect/quickstart_zh.html)

## When a high gain score is misleading

Imagine a measurement and a noisy copy of it. A tree may split on both. Does the copy still help once the original is known?

In a paired synthetic experiment, we gave XGBoost 10 signal columns, 10 correlated copies (ρ = 0.95) and 60 noise columns. Across 12 datasets, conditional permutation importance (CPI) retained **120 of 120 signals and only 3 of 120 copies**. Keeping the same number of top-ranked columns by XGBoost's average split gain recovered 81 signals and retained 62 copies.

| Selection rule | Signals retained | Copies retained | Noise retained |
| --- | ---: | ---: | ---: |
| XGBoost gain, mean cutoff | 119 | 104 | 28 |
| XGBoost gain, same column count as CPI | 81 | 62 | 0 |
| CPI, BH target 0.10 | 120 | 3 | 20 |

CPI used 400 validation rows in addition to the 1,000 training rows. Its empirical false discovery rate was 0.142, above the target. On real data, the best choice depends on your objective. For example, recursive elimination reduced mean held-out RMSE on the ozone dataset from 5.95 with gain to 5.11, while retaining more columns. [See the paired results, all four datasets and limitations](https://jiantingfeng.github.io/skselect/gain_comparison.html).

## Install

Requires Python 3.12 or later.

```bash
python -m pip install skselect
```

The core uses NumPy, SciPy and scikit-learn. Choose extras for optional backends, DataFrames and plots.

```bash
python -m pip install "skselect[xgboost,lightgbm,dataframes,plotting]"
```

## Select columns and reuse the result

This example runs with the core installation. Fit on training rows, then transform new rows with the same selector.

```python
from skselect import make_collinear_synthetic, select_features

X, y, _ = make_collinear_synthetic(
    n_samples=1000, n_features=30, n_informative=6,
    n_redundant_collinear=6, rho=0.9, random_state=42,
)
X_train, selector = select_features(
    X[:800], y[:800], backend="sklearn", return_selector=True, random_state=42,
)
X_test = selector.transform(X[800:])
print(selector.selected_features_)
print(selector.report(top_n=8))
```

The default `method="auto"` uses CPI for up to 80 columns. For wider inputs it ranks columns first, then applies CPI to the candidates. Set the backend and seed explicitly when comparing runs.

## Evaluate a pipeline

Fitting the selector before cross-validation would expose the validation labels. Put it inside each training fold instead.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import make_selection_pipeline

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe = make_selection_pipeline(model, method="gain", backend="sklearn", random_state=7)
print(cross_val_score(pipe, X, y, cv=3, scoring="roc_auc", error_score="raise"))
```

The pipeline keeps at least one column by default. Compare `raw_support_` with `get_support()` to identify any column added by this minimum.

## Choose a method

| Goal | Method | What to check |
| --- | --- | --- |
| Rank columns quickly | `gain` | For XGBoost this sums gains across splits. Native `gain` averages them. |
| Measure a validation score drop | `permutation` | Supply both `X_val` and `y_val`. |
| Compare scores with shuffled targets | `null_importance` | The default requires 50 extra fits. |
| Pick a subset on a validation curve | `rfe` | Evaluate the final model on separate test rows. |
| Find relevant features, including proxies | `boruta_shap` | Correlated columns may survive together. |
| Compare a feature with a paired copy | `knockoffs` | The fitted Gaussian approximation affects calibration. |
| Measure information beyond the other columns | `cpi` | Check the conditional model and residual distribution. |

Use `TwoStageFeatureSelector` to combine methods or backends. The second stage can only select columns that survived the first.

## Learn more

- [Quickstart](https://jiantingfeng.github.io/skselect/quickstart.html) covers validation, missing data, categorical columns and reporting.
- [Methods and assumptions](https://jiantingfeng.github.io/skselect/methods.html) explains the statistics and links to the [bibliography](https://jiantingfeng.github.io/skselect/references.html).
- [Benchmark results](https://jiantingfeng.github.io/skselect/benchmarks.html) include the data generator, per-run selections and uncertainty estimates.
- [Release files](https://github.com/JiantingFeng/skselect/releases/latest) include the wheel, source distribution, checksums and offline documentation.
- [Development and releases](https://github.com/JiantingFeng/skselect/blob/main/RELEASING.md) explains how to build and test the project.
