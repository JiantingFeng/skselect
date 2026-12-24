# skselect

## When is a second measurement redundant?

A sensor records a measurement. A second column contains a noisy copy. A tree can split on either column, so both may earn a high gain score. **Conditional permutation importance (CPI)** asks how much predictive information each column adds once the other columns are known.

In 12 simulated datasets, each with 10 signals and 10 copies at correlation 0.95, CPI retained **120 of 120 signals and 3 of 120 copies**. We also ranked the columns by XGBoost's average split gain and kept exactly as many columns as CPI in each run.

| Across 12 runs | Signals retained | Copies retained | Noise columns retained |
| --- | ---: | ---: | ---: |
| XGBoost average gain, mean cutoff | 119 | 104 | 28 |
| Total gain, mean cutoff | 120 | 68 | 0 |
| Average gain, same count as CPI | 81 | 62 | 0 |
| CPI | **120** | **3** | 20 |

Switch between **Gain @ k** and **CPI** in the chart to compare the same column budget. Focus a pair to see its selection counts. The chart omits the 60 independent noise columns per dataset. Those columns matter. CPI's empirical false discovery rate was 0.142, above its 0.10 target.

## Run one paired example

Install the XGBoost extra in a Python 3.12+ environment.

```bash
python -m pip install "skselect[xgboost]"
```

Start with the first of the 12 seeds. Both rules below use the very same fitted XGBoost model. The first 10 columns generate the response. The next 10 are their copies.

```python
from sklearn.feature_selection import SelectFromModel
from skselect import XGBFeatureSelector, make_collinear_synthetic

X, y, truth = make_collinear_synthetic(n_samples=1400, rho=0.95, random_state=95000)
cpi = XGBFeatureSelector(method="cpi", fdr=0.10, n_jobs=4, random_state=95000)
cpi.fit(X[:1000], y[:1000], X_val=X[1000:], y_val=y[1000:])

gain = SelectFromModel(cpi.fitted_estimator_, prefit=True, threshold="mean")
for name, rule in [("Gain", gain), ("CPI", cpi)]:
    mask = rule.get_support()
    print(name, mask[truth["signal_indices"]].sum(),
          mask[truth["collinear_indices"]].sum(), mask[truth["noise_indices"]].sum())
```

With the published example settings, the three counts are signals, copies and noise.

```text
Gain 10 10 2
CPI 10 2 1
```

CPI uses 400 validation rows to estimate changes in loss. Gain uses the training splits alone. The [full comparison](gain_comparison.md) also gives gain all 1,400 rows, checks five correlations and shows how the methods perform on real data.

## What if you care about prediction?

On Los Angeles ozone data, recursive elimination kept seven of twelve predictors on average. It reduced held-out RMSE from 5.95 with average gain to 5.11. On Sonar, null importance used fewer than half as many columns as gain and slightly increased mean ROC AUC. Using all 60 columns scored higher still. [Compare the outer folds](gain_comparison.md#prediction).

| Next step | Guide |
| --- | --- |
| Use the core package without XGBoost | [Quickstart](quickstart.md) |
| Fit a selector inside cross-validation | [Pipelines](quickstart.md#pipeline) |
| Choose among the seven methods | [Statistical assumptions](methods.md) |
| Inspect an empty selection or a fallback column | [API reference](api_reference.md) |
| Check per-run uncertainty and timing | [Synthetic benchmarks](benchmarks.md) |
| Read code, formulas and signatures as plain text | [For agents](agents.md) |

## Documentation

[Interactive site](https://jiantingfeng.github.io/skselect/) · [Quickstart](quickstart.md) · [Gain comparison](gain_comparison.md) · [Real data](real_data.md) · [Methods](methods.md) · [API](api_reference.md) · [Benchmarks](benchmarks.md) · [References](references.md) · [For agents](agents.md)
