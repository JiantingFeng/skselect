# Beyond XGBoost gain

Gain tells you which features improved the splits in a fitted tree. Removing redundant measurements, minimizing prediction error on new rows and keeping a small set of useful variables are different goals. Each calls for a different comparison.

- **Remove noisy copies.** With the same column count in each simulated dataset, conditional permutation importance (CPI) recovered 120 signal columns across 12 runs. Average gain recovered 81.
- **Improve prediction.** Recursive feature elimination (RFE) lowered ozone prediction error in all five time-ordered test blocks. It kept more columns than gain.
- **Reduce the input width.** On Sonar, null importance retained 11.2 of 60 columns and achieved a mean ROC AUC of 0.900. Average gain retained 23.4 and achieved 0.887.

The four datasets also include cases where selecting fewer columns hurt predictive performance.

<a id="design"></a>

## One model, three ways to rank columns

For each of 12 seeds at each correlation, we generated 80 columns. Ten signals enter the response. Each signal has one proxy, and another 60 columns are independent noise. Each proxy has the form $X'_j=\rho X_j+\sqrt{1-\rho^2}\,\eta_j$ with independent standard normal noise $\eta_j$.

The default `XGBFeatureSelector` fitted a 150-tree XGBoost regressor to 1,000 rows. Its scoring model is available as `fitted_estimator_`. We extracted both gain rankings from that exact model and used 400 additional rows for CPI. [Run the first seed](#example) or inspect the [selection records for all 60 datasets](../benchmarks/results/gain_synthetic.json).

| Label | Rule |
| --- | --- |
| Avg. gain | XGBoost's `gain` averages the improvement over splits using each feature. Apply scikit-learn's `SelectFromModel` with the mean threshold. |
| Total gain | Sum improvements over all splits on a feature and keep scores above the mean. This matches `skselect`'s `method="gain"` for XGBoost. |
| Gain @ k | Rank by average gain and retain exactly the number of columns CPI selected on that dataset. This isolates the effect of ranking at the same width. |
| CPI | Permute validation residuals, measure the increase in loss, then apply the BH procedure at 0.10. |
| Gain, all rows | Refit the same XGBoost configuration with all 1,400 rows before applying the average-gain rule. |

[XGBoost defines both gain scores](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.get_score). It does not prescribe a selection threshold. We use the [scikit-learn mean cutoff](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html). Features absent from every split receive a score of zero.

<a id="selection-at-correlation-095"></a>

### Which signals and proxies survive?

Switch between **Gain @ k** and **CPI** to compare methods that kept the same number of columns in each run. Focus a pair to see how often each column survived. The chart shows only the ten signal–proxy pairs.

The table fixes the correlation at **0.95** and includes the independent noise columns. Across 12 runs there are 120 opportunities to select a signal, 120 to select a proxy and 720 to select independent noise. Empirical FDR averages the false discovery proportion of each run, including empty selections.

<!-- gain-synthetic -->

| Rule | Signals | Proxies | Noise | Empirical FDR |
| --- | ---: | ---: | ---: | ---: |
| Avg. gain | 119 | 104 | 28 | 0.525 |
| Total gain | 120 | 68 | 0 | 0.360 |
| Gain @ k | 81 | 62 | 0 | 0.434 |
| CPI | 120 | 3 | 20 | 0.142 |
| Gain, all rows | 119 | 106 | 13 | 0.498 |

<!-- /gain-synthetic -->

At equal width, CPI retained a mean of **3.25 more signals per dataset** than average gain. An approximate paired 95% t interval runs from 2.43 to 4.07. The independent units are the 12 generated datasets. The interval is exploratory because we examined several settings before choosing examples. It does not adjust for those comparisons.

The 20 independent noise selections under CPI are a reminder that proxy rejection measures just one kind of error. Its empirical FDR exceeded the configured 0.10 target. This simulation favors ridge conditioning because its features have a linear Gaussian relationship. Check the [conditional model assumptions](methods.md#cpi) before applying that interpretation elsewhere.

### Does the pattern persist?

The entries below are **mean signals / mean proxies** selected out of ten of each kind. At correlation zero the designated proxies are independent noise. The [original benchmark suite](benchmarks.md) uses different tree counts across methods. Its `gain` rows refer to total gain.

<!-- gain-sweep -->

| ρ | Avg. gain | Total gain | Gain @ k | CPI | Gain, all rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 10.00 / 0.83 | 10.00 / 0.00 | 9.75 / 0.08 | 10.00 / 0.33 | 10.00 / 0.42 |
| 0.50 | 10.00 / 2.00 | 10.00 / 0.08 | 9.17 / 0.50 | 10.00 / 0.08 | 10.00 / 1.92 |
| 0.85 | 9.92 / 7.08 | 10.00 / 3.25 | 7.08 / 3.58 | 10.00 / 0.17 | 10.00 / 6.83 |
| 0.90 | 10.00 / 7.58 | 10.00 / 4.00 | 6.92 / 4.08 | 10.00 / 0.25 | 10.00 / 7.50 |
| 0.95 | 9.92 / 8.67 | 10.00 / 5.67 | 6.75 / 5.17 | 10.00 / 0.25 | 9.92 / 8.83 |

<!-- /gain-sweep -->

<a id="prediction"></a>

## Prediction on real data

We compared seven strategies on the same five outer splits of each dataset. In every case the final predictor was an XGBoost model refitted on the selected columns using all outer training rows. This separates the effect of selection from changing the final learner. It is a different experiment from the [scikit-learn pipeline examples](real_data.md).

Each cell gives **mean held-out score / mean columns used**. Lower RMSE is better for Diabetes and Ozone. Higher ROC AUC is better for Wisconsin and Sonar.

<!-- gain-real -->

| Rule | Diabetes RMSE | Wisconsin AUC | Sonar AUC | Ozone RMSE |
| --- | ---: | ---: | ---: | ---: |
| All columns | 59.16 / 10.0 | 0.9943 / 30.0 | 0.9503 / 60.0 | 5.24 / 12.0 |
| Avg. gain | 61.31 / 2.6 | 0.9773 / 5.4 | 0.8870 / 23.4 | 5.95 / 3.4 |
| Total gain | 62.76 / 2.6 | 0.9895 / 6.6 | 0.9304 / 18.8 | 5.96 / 3.8 |
| RFE | 57.95 / 8.2 | 0.9917 / 10.4 | 0.9319 / 33.4 | 5.11 / 7.0 |
| Null importance | 62.91 / 3.0 | 0.9933 / 11.4 | 0.9002 / 11.2 | 7.31 / 1.4 |
| Boruta-SHAP | 62.27 / 4.4 | 0.9922 / 9.2 | 0.8486 / 7.8 | 6.35 / 4.8 |
| CPI | 75.70 / 1.2 | 0.5000 / 0.0 | 0.5000 / 0.0 | 9.04 / 0.2 |

<!-- /gain-real -->

- **Ozone.** RFE improved on average gain in all five test blocks and used seven columns on average, compared with 3.4 for gain. Using all twelve columns also beat gain. The data include same-day weather measurements, so the exercise evaluates retrospective prediction.
- **Sonar.** Total gain improved on average gain in every fold, while null importance improved on it in three folds. All columns together gave the best mean ROC AUC. The small difference between null importance and gain should be judged alongside the fold variation.
- **Wisconsin.** Null importance and Boruta-SHAP both improved average ROC AUC relative to average gain, using more columns. The full model still scored highest.
- **Diabetes.** RFE improved on average gain in four folds. CPI often retained too few features for a useful predictor.

CPI returned an empty set in every Wisconsin and Sonar fold. We used a constant prediction from the training distribution whenever no columns survived. A constant binary score has ROC AUC 0.5. The convenience pipeline's usual one-column minimum would answer a different question.

### Evaluation protocol

Diabetes uses shuffled K-fold splits. Wisconsin and Sonar use stratified shuffled folds. The split seed is 42. Ozone uses expanding training windows followed by the next 33 complete days. Classification metrics use the malignant and metal-cylinder labels as positive. See [dataset sources and preprocessing](real_data.md#examples).

RFE and CPI reserve the last quarter of each Ozone training window or a seeded quarter of each other training fold for validation. RFE removes 20% of remaining features per round and selects by ROC AUC or negative RMSE. Null importance and Boruta-SHAP each run 30 rounds. CPI uses ten repetitions. Outer test rows never enter model fitting or feature selection for their fold. The five scores are descriptive and their training sets overlap. The true conditional signal labels are unknown on these datasets.

[Download the fold records](../benchmarks/results/gain_real.json) to inspect individual held-out scores and column names. No conclusion about population FDR follows from these predictive metrics.

<a id="example"></a>

## Run one paired example

Install `skselect[xgboost]` and run the first seed at correlation 0.95. Both rules below use the same fitted XGBoost model. The three counts are signals, proxies and independent noise, in that order.

```python
from sklearn.feature_selection import SelectFromModel
from skselect import XGBFeatureSelector, make_collinear_synthetic

X, y, truth = make_collinear_synthetic(
    n_samples=1400, rho=0.95, random_state=95000
)
cpi = XGBFeatureSelector(
    method="cpi", fdr=0.10, n_jobs=4, random_state=95000
)
cpi.fit(X[:1000], y[:1000], X_val=X[1000:], y_val=y[1000:])

gain = SelectFromModel(
    cpi.fitted_estimator_, prefit=True, threshold="mean"
)
groups = ["signal_indices", "collinear_indices", "noise_indices"]
for name, rule in [("Gain", gain), ("CPI", cpi)]:
    mask = rule.get_support()
    counts = [mask[truth[group]].sum() for group in groups]
    print(name, *counts)
```

```text
Gain 10 10 2
CPI 10 2 1
```

## Reproduce both comparisons

Install the extras and save [compare_gain.py](../examples/compare_gain.py) and [real_data.py](../examples/real_data.py) in the same directory. The first experiment generates its data locally. The second downloads two public files with pinned checksums.

```bash
python -m pip install "skselect[xgboost,dataframes]"
python compare_gain.py --output gain_synthetic.json
python compare_gain.py --real --output gain_real.json
```

To reproduce the published environment from a checkout, use `uv sync --locked --no-dev --extra xgboost --extra dataframes` and run the scripts in `examples/` with `uv run --no-sync python`.
