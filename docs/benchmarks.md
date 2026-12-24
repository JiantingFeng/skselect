# Synthetic benchmarks

The experiments ask whether a method retains the columns that generated a response while discarding correlated proxies. The ground truth is available by construction. On [real data](real_data.md), the guide reports held-out scores and retained columns instead.

## Read a result {#design}

Each dataset starts with independent standard normal signal columns. For each proxy, generate independent noise $\eta$ and set

$$
X_{\rm proxy}=\rho X_{\rm signal}+\sqrt{1-\rho^2}\,\eta .
$$

The response includes linear, sinusoidal, quadratic and pairwise interaction terms plus Gaussian noise with standard deviation 0.5. Proxies have no separate term. This favors a linear conditional model for the features even though the response is nonlinear. Results can change with skew, heavy tails or nonlinear feature dependence.

For true positives $TP$, false positives $FP$ and missed signals $FN$, the reported quantities are

$$
\begin{aligned}
\text{Power}&=\frac{TP}{TP+FN},&
\text{FDP}&=\frac{FP}{\max(1,TP+FP)},\\
\text{Proxy FPR}&=\frac{\text{selected proxies}}{\text{all proxies}},&
F_1&=\frac{2TP}{2TP+FP+FN}.
\end{aligned}
$$

An empty set scores zero on all four metrics. Each cell reports the arithmetic mean across independent dataset seeds, including empty selections. Empirical FDR means the mean of per-run FDP values. Sharing the same seed within a setting pairs the methods. The columns of a single dataset are not independent replications.

## Correlation sweep {#sweep}

Suite A uses 12 datasets at each of five correlations. Each has 1,000 training rows, 400 validation rows, 10 signals, 10 proxies and 60 noise columns. The scoring models are XGBoost regressors. Algorithms that need no validation data train on the 1,000 training rows only. The [home chart](index.md) uses individual selection counts from this suite.

At $\rho=0.95$, gain and CPI both retained all ten signals in these runs. CPI selected fewer proxies, but some other noise columns also survived. Its mean FDP exceeded the 0.10 target. Knockoff+ had a lower mean FDP and missed more signals. These comparisons describe this design, with substantial Monte Carlo uncertainty.

<!-- sweep -->

| Method at ρ = 0.95 | Power ± SE | FDR ± SE | Proxy FPR ± SE | F1 |
| --- | ---: | ---: | ---: | ---: |
| `gain` | 1.000 ± 0.000 | 0.364 ± 0.009 | 0.575 ± 0.022 | 0.777 |
| `permutation` | 1.000 ± 0.000 | 0.496 ± 0.010 | 0.883 ± 0.034 | 0.670 |
| `null_importance` | 0.992 ± 0.008 | 0.288 ± 0.015 | 0.408 ± 0.029 | 0.828 |
| `rfe` | 1.000 ± 0.000 | 0.238 ± 0.040 | 0.350 ± 0.066 | 0.859 |
| `boruta_shap` | 1.000 ± 0.000 | 0.474 ± 0.010 | 0.908 ± 0.034 | 0.689 |
| `knockoffs` | 0.983 ± 0.017 | 0.121 ± 0.045 | 0.158 ± 0.062 | 0.919 |
| `knockoffs_plus` | 0.500 ± 0.151 | 0.070 ± 0.036 | 0.092 ± 0.051 | 0.459 |
| `cpi` | 1.000 ± 0.000 | 0.134 ± 0.038 | 0.025 ± 0.018 | 0.923 |
| `two_stage_knockoffs` | 0.283 ± 0.121 | 0.062 ± 0.030 | 0.067 ± 0.033 | 0.277 |
| `two_stage_cpi` | 1.000 ± 0.000 | 0.074 ± 0.027 | 0.058 ± 0.029 | 0.959 |

<!-- /sweep -->

The ± values are pointwise Monte Carlo standard errors across 12 datasets, $s/\sqrt{12}$. A displayed zero means no observed variation at this precision. It does not establish perfect population performance. No simultaneous guarantee across the sweep is claimed.

[All five correlations, means and standard errors](../benchmarks/results/collinearity_summary.csv)

## Backend comparison {#backends}

Suite A2 uses eight independently generated datasets at $\rho=0.90$ with the same dimensions as Suite A. Within each dataset, compare XGBoost, LightGBM and scikit-learn histogram gradient boosting. The latter uses node gains even when the other backends use native TreeSHAP.

<!-- backends -->

| Backend | Method | Power | FDR | Proxy FPR |
| --- | --- | ---: | ---: | ---: |
| `xgboost` | `gain` | 1.000 | 0.314 | 0.463 |
| `xgboost` | `boruta_shap` | 1.000 | 0.386 | 0.637 |
| `xgboost` | `knockoffs` | 1.000 | 0.108 | 0.125 |
| `xgboost` | `knockoffs_plus` | 0.750 | 0.076 | 0.088 |
| `xgboost` | `cpi` | 1.000 | 0.066 | 0.013 |
| `lightgbm` | `gain` | 1.000 | 0.330 | 0.500 |
| `lightgbm` | `boruta_shap` | 1.000 | 0.349 | 0.538 |
| `lightgbm` | `knockoffs` | 0.962 | 0.156 | 0.175 |
| `lightgbm` | `knockoffs_plus` | 0.613 | 0.066 | 0.062 |
| `lightgbm` | `cpi` | 1.000 | 0.072 | 0.000 |
| `sklearn_histgb` | `gain` | 1.000 | 0.211 | 0.275 |
| `sklearn_histgb` | `boruta_shap` | 1.000 | 0.301 | 0.425 |
| `sklearn_histgb` | `knockoffs` | 1.000 | 0.171 | 0.188 |
| `sklearn_histgb` | `knockoffs_plus` | 0.625 | 0.074 | 0.088 |
| `sklearn_histgb` | `cpi` | 1.000 | 0.076 | 0.038 |

<!-- /backends -->

[Backend table and Monte Carlo standard errors](../benchmarks/results/backend_comparison.csv)

## Calibration across target levels {#calibration}

Suite B uses 1,100 training and 500 validation rows, 12 signals, eight proxies, 40 noise columns and $\rho=0.85$. Each target level has 16 datasets. The seed sets differ between levels, so changes from one row to the next include Monte Carlo noise. The score in each cell is **empirical FDR / power**.

<!-- calibration -->

| Target q | Knockoff | Knockoff+ | CPI |
| ---: | ---: | ---: | ---: |
| 0.05 | 0.070 / 0.974 | 0.000 / 0.000 | 0.028 / 1.000 |
| 0.10 | 0.122 / 1.000 | 0.057 / 0.995 | 0.078 / 1.000 |
| 0.15 | 0.182 / 0.995 | 0.135 / 0.990 | 0.122 / 1.000 |
| 0.20 | 0.237 / 1.000 | 0.202 / 0.995 | 0.135 / 1.000 |
| 0.25 | 0.282 / 1.000 | 0.209 / 1.000 | 0.277 / 1.000 |

<!-- /calibration -->

The original offset-zero filter targets a modified false discovery criterion under ideal assumptions. Its ordinary empirical FDR is shown for comparison. At $q=0.05$, Knockoff+ needs at least 20 discoveries for a nonempty set. Zero observed FDR with zero power is an abstention. Neither the estimated Gaussian sampler nor a fitted conditional model establishes universal calibration. See the [assumptions](methods.md#knockoffs).

[Calibration table with uncertainty](../benchmarks/results/fdr_calibration.csv)

## Runtime profile {#runtime}

Suite C uses one draw per size at $\rho=0.90$ and seed 2026. Column headers give **training rows × features**. Validation sizes are 200, 450 and 900. Timings cover fitting, including any internal repeated fits. These single-run seconds are illustrative. A single draw provides no estimate of run-to-run timing variability.

<!-- runtime -->

| Method | 500 × 50 | 1,500 × 100 | 3,000 × 200 |
| --- | ---: | ---: | ---: |
| `gain` | 0.09 | 0.22 | 0.54 |
| `permutation` | 0.38 | 2.37 | 3.72 |
| `null_importance` | 0.41 | 1.01 | 2.52 |
| `rfe` | 0.76 | 1.80 | 4.39 |
| `boruta_shap` | 0.69 | 1.88 | 5.01 |
| `knockoffs` | 0.22 | 0.59 | 1.54 |
| `knockoffs_plus` | 0.22 | 0.58 | 1.51 |
| `cpi` | 0.34 | 0.54 | 1.55 |
| `two_stage_knockoffs` | 0.13 | 0.33 | 0.75 |
| `two_stage_cpi` | 0.47 | 1.09 | 2.25 |

<!-- /runtime -->

[Timing data](../benchmarks/results/runtime_profile.csv)

## Reproduce the study {#reproduce}

The suite records 600 fits in A, 120 in A2, 240 in B and 30 in C. This counts calls to a selector's `fit`, which may train multiple internal models. Within A and A2 the first ten columns are signals. Within B the first twelve are signals. In every suite the remaining columns up to zero-based index 19 are proxies, and noise starts at index 20.

`knockoffs_plus` is a report label for `method="knockoffs", knockoff_offset=1`. The plain `knockoffs` rows use offset zero. `two_stage_cpi` runs a null-importance screen, while `two_stage_knockoffs` starts with gain. Both keep 35% of columns before stage two. Suite A varies the tree count by method. Use A2 for comparisons with matched boosting rounds.

```bash
uv sync --locked --no-dev --extra xgboost --extra lightgbm
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-sync python benchmarks/run_benchmark.py
```

- [Experiment script](../benchmarks/run_benchmark.py) contains the seed formulas and full model settings.
- [Per-run selections](../benchmarks/results/replicates.jsonl) include zero-based indices, seed, metrics and elapsed time for each trial.
- [Summary JSON](../benchmarks/results/benchmark_results.json) records software versions, aggregate metrics and total runtime. The per-run and Suite C field `fdr` stores a single FDP.
