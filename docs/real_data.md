# Real data

How much predictive accuracy remains after selection? This page compares four real datasets, using the same held-out rows for every method within a dataset. The clearest trade-off appears on Wisconsin Diagnostic Breast Cancer. A gain screen retained 5.6 of 30 columns on average and achieved a mean ROC AUC of 0.9938. With all 30 columns the mean was 0.9953.

The true conditional signal set is unknown in these datasets. We report predictive scores and the columns that survive. Use the [synthetic benchmarks](benchmarks.md) to measure power and false discoveries against known labels.

Here, “gain” means the selector's total split gain. The final predictors are scikit-learn models. To compare XGBoost's **average** split gain against RFE and null importance with XGBoost as the final predictor, see the [separate head-to-head experiment](gain_comparison.md#prediction).

<a id="stability"></a>

## Which columns survived each fold?

Compare the same five training folds across methods. A filled square marks a column that passed the selector. An outlined plus marks a column added solely to satisfy the one-column minimum. A dash means the model did not use that column. The [fold-level records](../benchmarks/results/real_data.json) also include every held-out score.


<a id="run"></a>

## Run the examples

Save the [example script](../examples/real_data.py) and run these commands from its directory. The default command reads two datasets bundled with scikit-learn. The last command also downloads Sonar from UCI and Ozone from OpenML. The script checks both files against pinned SHA-256 hashes before parsing them.

```bash
python -m pip install "skselect[dataframes,xgboost]"
python real_data.py
python real_data.py --dataset all --output real_data.json
```

For one dataset, use `--dataset diabetes`, `--dataset wisconsin`, `--dataset sonar` or `--dataset ozone`. The [fold-level outputs](../benchmarks/results/real_data.json) contain no raw observations.

<a id="examples"></a>

## Four examples

### Diabetes · regression

[Efron et al. (2004), Table 1](https://arxiv.org/pdf/math/0406456#page=3) describe 442 observations and ten baseline variables. Use [`load_diabetes(scaled=False)`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) so that scaling is fitted inside each training fold. The outcome is a numeric one-year progression measure. Its values happen to be integers, so set `task="regression"`.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import make_selection_pipeline

X, y = load_diabetes(return_X_y=True, scaled=False, as_frame=True)
pipe = make_selection_pipeline(
    make_pipeline(StandardScaler(), Ridge()),
    method="gain", task="regression", backend="sklearn", random_state=42,
)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
out = cross_validate(
    pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error",
    return_estimator=True, error_score="raise",
)
for model, score in zip(out["estimator"], out["test_score"]):
    print(round(-score, 2), model.named_steps["select"].selected_features_)
```

This short recipe fixes the selector seed. The comparison script uses seed 42 plus the zero-based fold number. In the comparison, gain retained `bmi` and `s5` in all five folds, but the full ridge model had the lowest average error.

### Wisconsin Diagnostic Breast Cancer · classification

The [UCI diagnostic dataset](https://doi.org/10.24432/C5DW2B) has 569 samples and 30 numeric features. The [scikit-learn multicollinearity example](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html) uses it to show how correlated predictors can mask individual permutation effects. Our comparison uses the malignant label as the positive class, standardization within folds and logistic regression.

Gain kept `mean concave points`, `worst texture`, `worst perimeter` and `worst concave points` in every fold. CPI found no columns at its raw cutoff in any fold. Each of the five one-column models therefore used the pipeline's fallback. These results illustrate a selection problem and have no clinical use.

### Sonar · classification

[Breiman (2001), Table 1](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf#page=9) includes Sonar. [UCI Sonar](https://doi.org/10.24432/C5T01Q) has 208 returns, each described by energy in 60 bands. The positive label is `M`, a metal cylinder. Use `--dataset sonar` to compare gain, CPI and Knockoff+ with the same standardized logistic regression model.

The difference between gain and all columns was small compared with variation across folds. Each fold is a split of recorded returns. It does not measure transfer to unfamiliar physical objects or new recording conditions.

### Los Angeles ozone · time-ordered regression

[Kursa and Rudnicki (2010), §3, pp. 5–6](https://www.jstatsoft.org/article/download/v036i11/417#page=5) use `mlbench::Ozone`, remove incomplete days and predict `V4`, the daily maximum one-hour ozone reading. We verified the [OpenML 41197 file](https://www.openml.org/d/41197) against [mlbench's Ozone data](https://search.r-project.org/CRAN/refmans/mlbench/html/Ozone.html) across all 366 rows, 13 columns and missing entries. Complete-case filtering leaves 203 days and 12 predictors. The three calendar fields are categorical.

Sort order is preserved. Five expanding training sets contain 38, 71, 104, 137 and 170 complete days. Each is followed by the next 33 complete days for testing. XGBoost computes the gain or shadow-feature scores. The final predictor is scikit-learn's histogram gradient boosting regressor. The Boruta variant uses 30 rounds and native TreeSHAP. The paper used random forests. Same-day weather measurements make this a retrospective prediction exercise. Complete-case filtering and serial dependence limit generalization.

<a id="scores"></a>

## Held-out results

Each row summarizes five folds. RMSE is in outcome units and lower is better. ROC AUC is unitless and higher is better. The ± value is the sample standard deviation across folds. Overlapping training sets preclude treating those five scores as independent estimates for a confidence interval.

| Dataset | Method | Held-out metric | Mean ± fold SD | Mean columns used | Empty before minimum |
| --- | --- | --- | ---: | ---: | ---: |
| Diabetes | All columns | RMSE | 54.83 ± 2.87 | 10.0 | — |
| Diabetes | Gain | RMSE | 56.62 ± 3.85 | 2.6 | 0/5 |
| Diabetes | CPI | RMSE | 64.15 ± 3.59 | 1.2 | 1/5 |
| Wisconsin | All columns | ROC AUC | 0.9953 ± 0.0060 | 30.0 | — |
| Wisconsin | Gain | ROC AUC | 0.9938 ± 0.0067 | 5.6 | 0/5 |
| Wisconsin | CPI | ROC AUC | 0.8677 ± 0.1243 | 1.0 | 5/5 |
| Sonar | All columns | ROC AUC | 0.8453 ± 0.0600 | 60.0 | — |
| Sonar | Gain | ROC AUC | 0.8516 ± 0.0503 | 17.2 | 0/5 |
| Sonar | CPI | ROC AUC | 0.6574 ± 0.0356 | 1.0 | 5/5 |
| Sonar | Knockoff+ | ROC AUC | 0.6525 ± 0.1057 | 1.0 | 5/5 |
| Ozone | All columns | RMSE | 5.30 ± 0.92 | 12.0 | — |
| Ozone | Gain | RMSE | 5.95 ± 1.01 | 3.8 | 0/5 |
| Ozone | Boruta-SHAP | RMSE | 6.27 ± 2.20 | 5.0 | 1/5 |

**Read the last column first.** The prediction pipeline keeps at least one column by default. Where the raw selection is empty, the top-scoring column enters the predictor solely to let it fit. The saved `raw_count` and `selected` fields make that distinction explicit. Use a standalone selector with `min_features_to_select=0` to preserve an empty result.

Diabetes uses shuffled five-fold splits. Wisconsin and Sonar use stratified shuffled five-fold splits. All three use seed 42 for splitting and a scikit-learn histogram gradient booster for selection. CPI uses a quarter of each outer training fold for internal validation. Its BH target and the Knockoff+ target are both 0.10. There is no tuning on outer test scores.

<a id="literature"></a>

## Which datasets did the papers use?

The following source map distinguishes the authors' analyses from the examples above. Each worked example fits new models. No published numerical result is claimed as a replication.

| Source and location | Real data in the paper | Relationship to this guide |
| --- | --- | --- |
| [Breiman, 2001, Tables 1 and 5](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf#page=9) | Sonar and Ionosphere classification, among other tasks. Table 5 includes a 330-row, 8-input ozone benchmark. | We use Sonar. The ozone example above follows the 366-row Boruta source. |
| [Efron et al., 2004, Table 1](https://arxiv.org/pdf/math/0406456#page=3) | The 442-row diabetes regression study with 10 baseline features | Same dataset family, new selection and evaluation procedure |
| [Kursa & Rudnicki, 2010, §3](https://www.jstatsoft.org/article/download/v036i11/417#page=5) | Los Angeles ozone, 1976. Section 4 uses artificial Madelon data. | Same Ozone values and complete-case rule, different learner and validation |
| [Barber & Candès, 2015, §4](https://arxiv.org/pdf/1404.5609#page=24) | A drug-resistance dataset in the fixed-design knockoff paper | Literature context only |
| [Candès et al., 2018, §7](https://arxiv.org/pdf/1610.02351#page=27) | Wellcome Trust Case Control Consortium Crohn's disease study | Literature context only. Sonar is a small example of the package's approximate Gaussian sampler. |
| [Watson & Wright, 2021, §§4.5.1–4.5.2](https://link.springer.com/article/10.1007/s10994-021-06030-6) | Boston housing and 94 breast cancer arrays from GEO series GSE3165, platform GPL887 | Neither was used here. Wisconsin consists of diagnostic measurements and is a different dataset. |
| [Chamma, Engemann & Thirion, 2023, §5.4 and Fig. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/d60e14c19cd6e0fc38556ad29ac8fbc9-Paper-Conference.pdf#page=8) | UK Biobank imaging and social variables for several prediction tasks | Literature context only. Our examples do not require UK Biobank access. |

The [bibliography](references.md) links to the published papers. The [fold records](../benchmarks/results/real_data.json) include the data dimensions, score, sample counts, original selection count and names used by each fitted model.
