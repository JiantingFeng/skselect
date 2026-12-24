# Synthetic benchmarks

The experiments ask whether a method retains the columns that generated a response while discarding correlated proxies. The ground truth is available by construction. On [real data](real_data.md), the guide reports held-out scores and retained columns instead.

<a id="design"></a>

## Read a result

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

<a id="sweep"></a>

## Correlation sweep

Suite A uses 12 datasets at each of five correlations. Each has 1,000 training rows, 400 validation rows, 10 signals, 10 proxies and 60 noise columns. The scoring models are XGBoost regressors. Algorithms that need no validation data train on the 1,000 training rows only. The chart here shows selections from Suite A. For a comparison using the same fitted trees, see [Beyond XGBoost gain](gain_comparison.md).

At $\rho=0.95$, total gain and CPI both retained all ten signals in these runs. CPI selected fewer proxies, but some independent noise columns also survived. Its mean FDP exceeded the 0.10 target. Knockoff+ had a lower mean FDP and missed more signals. These comparisons describe this design, with substantial Monte Carlo uncertainty.

<!-- sweep -->

| Method at ρ = 0.95 | Power ± SE | FDR ± SE | Proxy FPR ± SE | F1 |
| --- | ---: | ---: | ---: | ---: |
| `gain` | 1.000 ± 0.000 | 0.364 ± 0.009 | 0.575 ± 0.022 | 0.777 |
| `permutation` | 1.000 ± 0.000 | 0.496 ± 0.010 | 0.883 ± 0.034 | 0.670 |
| `null_importance` | 0.992 ± 0.008 | 0.288 ± 0.015 | 0.408 ± 0.029 | 0.828 |
| `rfe` | 1.000 ± 0.000 | 0.238 ± 0.040 | 0.350 ± 0.066 | 0.859 |
| `boruta_shap` | 1.000 ± 0.000 | 0.474 ± 0.010 | 0.908 ± 0.034 | 0.689 |
| `knockoffs` | 0.950 ± 0.023 | 0.119 ± 0.037 | 0.125 ± 0.035 | 0.906 |
| `knockoffs_plus` | 0.583 ± 0.149 | 0.042 ± 0.021 | 0.050 ± 0.026 | 0.561 |
| `cpi` | 1.000 ± 0.000 | 0.134 ± 0.038 | 0.025 ± 0.018 | 0.923 |
| `two_stage_knockoffs` | 0.392 ± 0.140 | 0.058 ± 0.026 | 0.067 ± 0.031 | 0.374 |
| `two_stage_cpi` | 1.000 ± 0.000 | 0.074 ± 0.027 | 0.058 ± 0.029 | 0.959 |

<!-- /sweep -->

The ± values are pointwise Monte Carlo standard errors across 12 datasets, $s/\sqrt{12}$. A displayed zero means no observed variation at this precision. It does not establish perfect population performance. No simultaneous guarantee across the sweep is claimed.

### A paired comparison

For each of the 12 datasets at $\rho=0.95$, subtract the proxy selection rate for total gain from the rate for CPI. Each difference uses the same signal, proxy and noise draws for both methods. A negative difference favors CPI for this particular objective.

<!-- paired -->

The mean difference was **-55.0 percentage points** (approximate 95% interval -61.4 to -48.6 points).

<!-- /paired -->

The interval uses the sample standard deviation of the 12 paired differences and a Student t critical value with 11 degrees of freedom. Treat it as a pointwise, exploratory summary of this simulation. It was chosen after examining the sweep, covers no other comparison and cannot establish a general calibration guarantee.

[All five correlations, means and standard errors](../benchmarks/results/collinearity_summary.csv)

<a id="backends"></a>

## Backend comparison

Suite A2 uses eight independently generated datasets at $\rho=0.90$ with the same dimensions as Suite A. Within each dataset, compare XGBoost, LightGBM and scikit-learn histogram gradient boosting. The latter uses node gains even when the other backends use native TreeSHAP.

<!-- backends -->

| Backend | Method | Power | FDR | Proxy FPR |
| --- | --- | ---: | ---: | ---: |
| `xgboost` | `gain` | 1.000 | 0.314 | 0.463 |
| `xgboost` | `boruta_shap` | 1.000 | 0.386 | 0.637 |
| `xgboost` | `knockoffs` | 0.988 | 0.177 | 0.200 |
| `xgboost` | `knockoffs_plus` | 0.625 | 0.093 | 0.113 |
| `xgboost` | `cpi` | 1.000 | 0.066 | 0.013 |
| `lightgbm` | `gain` | 1.000 | 0.330 | 0.500 |
| `lightgbm` | `boruta_shap` | 1.000 | 0.349 | 0.538 |
| `lightgbm` | `knockoffs` | 1.000 | 0.185 | 0.200 |
| `lightgbm` | `knockoffs_plus` | 0.850 | 0.119 | 0.138 |
| `lightgbm` | `cpi` | 1.000 | 0.072 | 0.000 |
| `sklearn_histgb` | `gain` | 1.000 | 0.211 | 0.275 |
| `sklearn_histgb` | `boruta_shap` | 1.000 | 0.301 | 0.425 |
| `sklearn_histgb` | `knockoffs` | 1.000 | 0.185 | 0.213 |
| `sklearn_histgb` | `knockoffs_plus` | 0.850 | 0.133 | 0.150 |
| `sklearn_histgb` | `cpi` | 1.000 | 0.076 | 0.038 |

<!-- /backends -->

[Backend table and Monte Carlo standard errors](../benchmarks/results/backend_comparison.csv)

<a id="calibration"></a>

## Calibration across target levels

Suite B uses 1,100 training and 500 validation rows, 12 signals, eight proxies, 40 noise columns and $\rho=0.85$. Each target level has 16 datasets. The seed sets differ between levels, so changes from one row to the next include Monte Carlo noise. The three method columns report **empirical FDR / power**. The last column averages $V/(R+1/q)$ across the same offset-zero trials, where $V$ is the number of false discoveries and $R$ is the total number of discoveries.

<!-- calibration -->

| Target q | Knockoff | Knockoff+ | CPI | Modified FDR (Knockoff) |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.071 / 0.995 | 0.000 / 0.000 | 0.028 / 1.000 | 0.029 |
| 0.10 | 0.154 / 0.995 | 0.083 / 0.984 | 0.078 / 1.000 | 0.096 |
| 0.15 | 0.200 / 0.995 | 0.139 / 0.984 | 0.122 / 1.000 | 0.144 |
| 0.20 | 0.274 / 1.000 | 0.174 / 0.990 | 0.135 / 1.000 | 0.216 |
| 0.25 | 0.230 / 1.000 | 0.181 / 1.000 | 0.277 / 1.000 | 0.187 |

<!-- /calibration -->

The original offset-zero filter targets a modified false discovery criterion under ideal assumptions. Its ordinary empirical FDR is shown for comparison. At $q=0.05$, Knockoff+ needs at least 20 discoveries for a nonempty set. Zero observed FDR with zero power is an abstention. Neither the estimated Gaussian sampler nor a fitted conditional model establishes universal calibration. See the [assumptions](methods.md#knockoffs).

[Calibration table with uncertainty](../benchmarks/results/fdr_calibration.csv)

<a id="runtime"></a>

## Runtime profile

Suite C uses one draw per size at $\rho=0.90$ and seed 2026. Column headers give **training rows × features**. Validation sizes are 200, 450 and 900. Timings cover fitting, including any internal repeated fits. These single-run seconds are illustrative. A single draw provides no estimate of run-to-run timing variability.

<!-- runtime -->

| Method | 500 × 50 | 1,500 × 100 | 3,000 × 200 |
| --- | ---: | ---: | ---: |
| `gain` | 0.09 | 0.22 | 0.54 |
| `permutation` | 1.34 | 2.43 | 3.83 |
| `null_importance` | 0.44 | 1.02 | 2.45 |
| `rfe` | 0.72 | 1.78 | 4.38 |
| `boruta_shap` | 0.72 | 1.90 | 5.03 |
| `knockoffs` | 0.22 | 0.58 | 1.52 |
| `knockoffs_plus` | 0.22 | 0.58 | 1.54 |
| `cpi` | 0.53 | 0.50 | 1.51 |
| `two_stage_knockoffs` | 0.13 | 0.33 | 0.74 |
| `two_stage_cpi` | 0.48 | 1.12 | 2.18 |

<!-- /runtime -->

[Timing data](../benchmarks/results/runtime_profile.csv)

<a id="reproduce"></a>

## Reproduce the study

The suite records 600 fits in A, 120 in A2, 240 in B and 30 in C. This counts calls to a selector's `fit`, which may train multiple internal models. Within A, A2 and C the first ten columns are signals. Within B the first twelve are signals. In every suite the remaining columns through zero-based index 19 are proxies, and noise starts at index 20.

`knockoffs_plus` is a report label for `method="knockoffs", knockoff_offset=1`. The plain `knockoffs` rows use offset zero. `two_stage_cpi` runs a null-importance screen, while `two_stage_knockoffs` starts with gain. Both keep 35% of columns before stage two. Suite A varies the tree count by method. Use A2 for comparisons with matched boosting rounds.

```bash
uv sync --locked --no-dev --extra xgboost --extra lightgbm
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-sync python benchmarks/run_benchmark.py
```

- [Experiment script](../benchmarks/run_benchmark.py) contains the seed formulas and full model settings.
- [Per-run selections](../benchmarks/results/replicates.jsonl) include zero-based indices, seed, metrics and elapsed time for each trial.
- [Summary JSON](../benchmarks/results/benchmark_results.json) records software versions, aggregate metrics and total runtime. The per-run and Suite C field `fdr` stores a single FDP.
