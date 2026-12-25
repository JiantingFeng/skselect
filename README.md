# ![skselect mark](https://raw.githubusercontent.com/JiantingFeng/skselect/main/assets/icon.svg) skselect

[![PyPI](https://img.shields.io/badge/PyPI-v0.1.1-da3d20?logo=pypi&logoColor=white&labelColor=17213f)](https://pypi.org/project/skselect/)
[![Tested on Python 3.12 to 3.15](https://img.shields.io/badge/Python-3.12%E2%80%933.15-4755ba?logo=python&logoColor=white&labelColor=17213f)](https://github.com/JiantingFeng/skselect/actions/workflows/ci.yml)
[![CI](https://img.shields.io/github/actions/workflow/status/JiantingFeng/skselect/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white&labelColor=17213f&color=4755ba)](https://github.com/JiantingFeng/skselect/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-quickstart-da3d20?logo=githubpages&logoColor=white&labelColor=17213f)](https://jiantingfeng.github.io/skselect/quickstart.html)
[![License](https://img.shields.io/badge/license-Apache--2.0-4755ba?labelColor=17213f)](https://github.com/JiantingFeng/skselect/blob/main/LICENSE)

**skselect** helps you choose which columns to keep for classification and regression. Seven methods share a scikit-learn interface, so you can rank features, compare subsets or test whether a correlated input adds information.

[Documentation](https://jiantingfeng.github.io/skselect/) · [Quickstart](https://jiantingfeng.github.io/skselect/quickstart.html) · [Methods](https://jiantingfeng.github.io/skselect/methods.html) · [API reference](https://jiantingfeng.github.io/skselect/api_reference.html) · [中文入门](https://jiantingfeng.github.io/skselect/quickstart_zh.html)

## Install

Python 3.12+ is required. Both examples run with the core package, which uses NumPy, SciPy and scikit-learn.

```bash
python -m pip install skselect
```

For XGBoost or LightGBM, install `skselect[xgboost]` or `skselect[lightgbm]`. The [optional extras](https://jiantingfeng.github.io/skselect/quickstart.html#install) also include `dataframes` for pandas and Polars and `plotting` for importance plots.

## Can three measurements replace thirteen?

A lab has 13 chemical measurements for every wine in its archive. Can it identify the grape variety of a new sample with only three tests? Compare the same classifier on the same five splits with and without feature selection.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from skselect import make_selection_pipeline

X, y = load_wine(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
reduced = make_selection_pipeline(
    GaussianNB(), method="gain", backend="sklearn",
    max_features=3, random_state=42,
)

for label, model in [("All 13", GaussianNB()), ("Up to 3", reduced)]:
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(label, f"{scores.mean():.1%}")
```

```text
All 13 97.2%
Up to 3 95.5%
```

Using three measurements cost about **1.7 percentage points** of mean accuracy in this example. The pipeline fits the selector on each training fold, so held-out labels cannot influence the choice of columns. [See which measurements survived and what happens with only two](https://jiantingfeng.github.io/skselect/index.html#wine).

## Reuse the same columns on new rows

For a train/test split, ask `select_features` for the fitted selector. This regression example uses scikit-learn's diabetes dataset. The numeric target happens to contain whole numbers, so we specify `task="regression"`.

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

Both matrices now have the same three columns in the same order. Use `selector.get_support()` for the Boolean mask or `selector.report()` to inspect the scores.

## Choose a method

| Question | Method | What to check |
| --- | --- | --- |
| Which inputs does my fitted model rely on? | `gain` | Fast first pass. For XGBoost, scores sum the gains across splits. |
| How far does my validation score fall if I shuffle a column? | `permutation` | Supply separate `X_val` and `y_val`. |
| Which features score higher than they do with shuffled labels? | `null_importance` | The default uses 50 extra fits. |
| How many features can I remove while keeping a good validation score? | `rfe` | Evaluate the chosen subset on separate test data. |
| Which features beat shuffled copies of the inputs? | `boruta_shap` | Correlated features may survive together. |
| Which features beat their paired synthetic controls? | `knockoffs` | Calibration depends on the Gaussian approximation. |
| Does a [second sensor](https://jiantingfeng.github.io/skselect/index.html#correlated) add information given the first? | `cpi` | Check how well the other inputs predict the feature being tested. |

The default `method="auto"` runs conditional permutation importance (CPI) on up to 80 columns. For wider inputs, it first screens by gain and runs CPI on the remaining candidates. Use [two explicit stages](https://jiantingfeng.github.io/skselect/quickstart.html#stages) to choose different methods or backends.

A standalone selector can return zero columns. The prediction pipeline keeps at least one by default. Compare `raw_support_` with `get_support()` to see whether a count limit changed the result.

## Learn more

- [Quickstart](https://jiantingfeng.github.io/skselect/quickstart.html) covers tuning, validation, missing data, categorical columns and reporting.
- [Real data](https://jiantingfeng.github.io/skselect/real_data.html) shows which columns survived each fold and how selection affected held-out scores.
- [Methods and assumptions](https://jiantingfeng.github.io/skselect/methods.html) and [synthetic benchmarks](https://jiantingfeng.github.io/skselect/benchmarks.html) cover statistical interpretation and false discoveries.
- [Release files](https://github.com/JiantingFeng/skselect/releases/latest) include the wheel, source distribution, checksums and offline documentation. [For agents](https://jiantingfeng.github.io/skselect/llms.txt) lists the Markdown pages and data files.
- [Development and releases](https://github.com/JiantingFeng/skselect/blob/main/RELEASING.md) explains how to build and test the project.
