# skselect

Feature selection for scikit-learn pipelines, XGBoost and LightGBM. Fit a selector on training data, inspect each column's score, and reuse the same columns on new rows. Classification and regression share one interface.

[Quickstart](docs/quickstart.md) · [Real data](docs/real_data.md) · [Methods](docs/methods.md) · [API reference](docs/api_reference.md) · [Benchmarks](docs/benchmarks.md) · [References](docs/references.md) · [For agents](llms.txt) · [中文入门](docs/quickstart_zh.md)

## Install from a private release

Download the wheel from the repository's **Releases** tab. In an active Python 3.12+ environment, run the following command from the download directory.

```bash
python -m pip install ./skselect-0.1.0-py3-none-any.whl
```

For the interactive guide, extract `skselect-docs.zip` and open `index.html`. No web server or public package index is required to read the guide.

## Install from source

Run these commands in the project root. The core requires Python 3.12+, NumPy, SciPy and scikit-learn. Parallel execution uses joblib and threadpoolctl installed with scikit-learn. Selection algorithms are implemented in the package. XGBoost and LightGBM supply their own TreeSHAP scores.

```bash
uv sync --locked --no-dev
uv run --no-sync python
```

In an existing virtual environment, choose the core installation or add optional backends, table support and plotting.

```bash
python -m pip install .
# Or, for all optional features
python -m pip install '.[xgboost,lightgbm,dataframes,plotting]'
```

## Select columns

This example uses only the core dependencies. Six columns generate the response, six are correlated proxies and eighteen are noise.

```python
from skselect import make_collinear_synthetic, select_features

X, y, meta = make_collinear_synthetic(
    n_samples=800, n_features=30, n_informative=6,
    n_redundant_collinear=6, rho=0.9, random_state=42,
)
X_selected, selector = select_features(
    X, y, backend="sklearn", return_selector=True, random_state=42,
)
print(X.shape, X_selected.shape)
print(selector.selected_features_)
print(selector.report(top_n=8))
```

With the locked toolchain this returns a matrix of shape `(800, 6)` with `x0` through `x5`. The default `method="auto"` uses conditional permutation importance (CPI) for up to 80 columns. For wider inputs it screens by importance before CPI. Set `backend` and `random_state` for reproducibility across installations.

## Evaluate a model

Fit the selector inside each training fold. Selecting on the full dataset before cross-validation would expose held-out labels to the selector.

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
print(cross_val_score(pipe, X, y, cv=3, scoring="roc_auc"))
```

## Choose a method

| Goal | Entry point | What to check |
| --- | --- | --- |
| Screen columns quickly | `gain` | The score depends on the estimator |
| Measure a validation score drop | `permutation` | Supply `X_val` and `y_val` |
| Compare scores with shuffled labels | `null_importance` | Defaults to 50 extra fits |
| Choose a subset using a validation curve | `rfe` | Keep a separate final test set |
| Find relevant features, including proxies | `boruta_shap` | Correlated columns may survive together |
| Estimate predictive information beyond other columns | `cpi` | The conditional model and residual distribution matter |
| Compare each feature with a paired copy | `knockoffs` | Gaussian approximation affects calibration |
| Combine methods or backends | `TwoStageFeatureSelector` | Stage two cannot recover a discarded column |

`fdr` is a target under assumptions. Check the [statistical limitations](docs/methods.md) and [per-run data](benchmarks/results/replicates.jsonl) before interpreting discoveries. The pipeline defaults to keeping at least one column. Compare `raw_support_` and `get_support()` to see the effect of count constraints.

## Develop and build offline documentation

The development environment uses [Python 3.15.3](.python-version), uv 0.14.0 and [locked Python dependencies](uv.lock). Building the docs also uses Bun 1.5.0 for [pinned browser assets](tools/bun.lock).

```bash
uv sync --locked --all-extras --all-groups
uv run --no-sync ruff check src tests benchmarks examples tools
uv run --no-sync ruff format --check src tests benchmarks examples tools
uv run --no-sync ty check src/skselect
uv run --no-sync mypy src/skselect
uv run --no-sync pytest -q --cov=skselect --cov-fail-under=90
uv run --no-sync python examples/quickstart_demo.py
uv run --no-sync python examples/real_data.py
uv run --no-sync python tools/build_docs.py
uv run --no-sync python tools/check_docs.py
uv build
uv run --no-sync python tools/check_dist.py
```

Open `site/index.html` directly. The site includes local fonts, search, equations, datasets and Markdown. Use `site/llms.txt` as an index or `site/llms-full.txt` for the complete English guide. The repository also has an [agent index](llms.txt). The [benchmark script](benchmarks/run_benchmark.py) refreshes the files in `benchmarks/results/` when run explicitly. Building the docs reads existing data.

See [release instructions](RELEASING.md) and the [changelog](CHANGELOG.md). The private `docs` branch contains the generated Markdown and HTML. Download `skselect-docs.zip` from a private release to use the interactive site without a server.
