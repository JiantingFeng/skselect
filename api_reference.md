# API reference

Import the seven public functions and classes from `skselect`. The [quickstart](quickstart.md) includes runnable examples. [Generated signatures](#signatures) show exact defaults from the package.

<a id="entry"></a>

## Function or estimator?

| Entry point | Use it when | Result |
| --- | --- | --- |
| `select_features(X, y, method="auto", ...)` | Exploring training data | Reduced input, or a tuple with the fitted selector |
| `make_selection_pipeline(estimator, ...)` | Evaluating a model with fold-local selection | An unfitted scikit-learn `Pipeline` |
| `FeatureSelector(estimator=None, *, method="auto", ...)` | Fitting once and transforming other data | A scikit-learn transformer |
| `XGBFeatureSelector(...)` | Using the XGBoost default estimator | Same interface with the XGBoost backend |
| `LGBMFeatureSelector(...)` | Using the LightGBM default estimator | Same interface with the LightGBM backend |
| `TwoStageFeatureSelector(...)` | Changing the screening ratio or combining backends | A transformer with fitted `stage1_` and `stage2_` |
| `make_collinear_synthetic(...)` | Testing selection against known labels | `(X, y, meta)` |

<a id="functions"></a>

## Convenience functions

### select_features

Pass `X`, `y` and optionally the method as positional arguments. All other options are keyword-only. `return_selector=False` returns the reduced data. With `True`, unpack `X_selected, selector`. The default `preserve_dataframe=True` keeps the original pandas or Polars columns where possible.

Pass `X_val` and `y_val` together. Extra keywords go to the selector constructor. `method="two_stage"` creates a `TwoStageFeatureSelector`. Shared `backend` sets both backend defaults. The shared estimator, significance levels and count limits apply to stage two. Explicit stage settings take precedence. A preconfigured stage instance supplies its own settings.

### make_selection_pipeline

`estimator` is the final predictor. `selector_estimator` is the optional evaluation model. The fitted pipeline exposes `named_steps["select"]` and `named_steps["model"]`. Use `select__` and `model__` in a parameter grid. Set `method="two_stage"` for two stages. The pipeline defaults to `min_features_to_select=1`. A zero minimum can yield an empty matrix that a downstream model cannot fit.

<a id="selector"></a>

## FeatureSelector

### Common parameters

| Parameter | Default | Contract |
| --- | --- | --- |
| `estimator` | `None` | A cloneable, unfitted estimator. Supplied estimators determine the backend. |
| `method` | `"auto"` | `auto`, `gain`, `permutation`, `null_importance`, `rfe`, `boruta_shap`, `knockoffs` or `cpi`. The method is keyword-only. |
| `backend` | `"auto"` | When no estimator is supplied, automatic priority is XGBoost, LightGBM, then scikit-learn HistGB. Set `"xgboost"`, `"lightgbm"` or `"sklearn"` explicitly to pin it. |
| `task` | `None` | Infer from the supplied estimator or target. Specify `"regression"` for integer-valued regression outcomes or `"classification"` for discrete labels. |
| `importance_type` | `"shap"` | `"shap"` or `"gain"` for null importance, RFE, Boruta and knockoffs. See [backend-specific scores](methods.md#gain). |
| `scoring` | `None` | Permutation and RFE use negative log loss for classification and negative RMSE for regression by default. Accepts a scorer name, an estimator scorer or a two-argument metric. Higher is better. |
| `n_jobs` | `-1` | Outer worker count. Use `1` for serial selection when cross-validation is already parallelized. |
| `random_state` | `None` | Integer seed for splits, randomized procedures and default models. |
| `min_features_to_select` | `0` | Add top-ranked columns if fewer survive. RFE visits subsets down to at least one column. |
| `max_features` | `None` | Cap the number retained. Must be no smaller than the minimum. |
| `threshold` | `None` | Strict score cutoff for gain (default mean), permutation or CPI (default zero). The latter two also require a passing p-value. |

### Method-specific options

| Parameter | Default | Used by |
| --- | --- | --- |
| `n_iter` | `50` | Target shuffles in null importance or shadow rounds in Boruta |
| `n_repeats` | `10` | Repeated perturbations per column in permutation and CPI |
| `quantile` | `0.95` | Column-specific quantile of the shuffled-target distribution |
| `shadow_quantile` | `1.0` | The Boruta reference quantile. A value of 1.0 uses the largest shadow score. |
| `include_tentative` | `False` | Include undecided Boruta features |
| `step` | `0.1` | RFE removal fraction in $(0,1)$ or positive integer count |
| `early_stopping_rounds` | `None` | Per-round RFE patience for supported boosting estimators |
| `rfe_tolerance` | `0.0001` | Absolute validation score tolerance for selecting the smallest visited subset |
| `val_fraction` | `0.25` | Internal validation fraction for RFE, CPI and auto if no explicit validation pair is supplied |
| `fdr` | `0.10` | Target for knockoffs and BH-adjusted CPI. See [assumptions](methods.md#errors). |
| `alpha` | `0.05` | Cutoff for permutation, Boruta and CPI with corrections other than BH |
| `p_adjust` | `None` | `"bonferroni"` for Boruta and `"bh"` for permutation and CPI by default. `"none"` skips adjustment. |
| `knockoff_solver` | `"mvr"` | Pairing rule. Alternatives are `"sdp"` and `"equi"`. |
| `knockoff_offset` | `1` | `1` gives Knockoff+, `0` gives the original filter. They target different error criteria. |
| `cpi_conditional_model` | `"auto"` | `"ridge"`, `"tree"`, `"xgb"`, `"lgbm"`, `"sklearn"` or a cloneable regressor for numeric targets. Categorical targets use a conditional classifier. |
| `nan_strategy` | `"auto"` | With automatic CPI, use tree fallback for incomplete conditioning data or request `"impute"`. `"tree_fallback"` also selects the automatic fallback. |

### Input, encoding and output

| Parameter | Default | Behavior |
| --- | --- | --- |
| `feature_types` | `None` | Infer from table dtypes or provide one `"q"` (quantitative) or `"c"` (categorical) per column. Set this explicitly for mixed object arrays. |
| `enable_categorical` | `True` | Enable backend categorical handling where supported. Category values are internally encoded even when the learner treats the codes as numeric. |
| `preserve_dataframe` | `False` | A selector returns a numeric NumPy array by default. Set this flag to preserve input columns and native dtypes. |

Use a dense NumPy array, a pandas DataFrame or a Polars DataFrame. The selector collects a Polars `LazyFrame` before processing it. Named columns must be unique. When both training and evaluation inputs have names, the selector checks them and restores the training order. Arrays use positional order. Unseen categories become `NaN` in the encoded representation. Preserving a frame keeps its original values. Call `set_output(transform="pandas")` or `set_output(transform="polars")` to choose a table output.

### Methods

| Call | Result |
| --- | --- |
| `fit(X, y, X_val=None, y_val=None, **fit_params)` | The fitted selector. Validation arguments must be supplied together. `permutation` requires both. |
| `transform(X)` | Selected columns in original training order |
| `fit_transform(X, y, ...)` | Fit followed by transformation of the training rows |
| `get_support(indices=False)` | Boolean mask, or zero-based positions with `indices=True` |
| `get_feature_names_out()` | Selected names. Arrays receive `x0`, `x1` and so on. |
| `summary()` | Ranked pandas table, or a list of dictionaries without pandas |
| `report(top_n=20)` | Plain text. Pass `None` for all rows. |
| `plot_importance(top_n=20, ax=None, title=None)` | A Matplotlib axes object. Requires the `plotting` extra. |

### Fitted attributes

| Attribute | Interpretation |
| --- | --- |
| `feature_names_in_`, `n_features_in_` | Original columns and width |
| `selected_features_`, `dropped_features_`, `n_features_selected_` | Final names and retained count |
| `raw_support_`, `support_` | Before and after count constraints |
| `backend_`, `task_`, `effective_method_` | Resolved backend, task and method. Wide auto uses `"two_stage_cpi"`. |
| `importances_`, `importances_std_` | One score per original column and an optional dispersion. CPI reports variation across validation rows. Permutation reports variation across repeats. |
| `p_values_`, `p_values_adj_` | Optional raw and adjusted values. Null importance copies its unadjusted tail fractions. Boruta reports the upper tail. |
| `ranking_`, `rfe_history_` | RFE rank and validation path. Each entry has `n_features`, `val_score`, `support_indices` and `best_iteration`. |
| `boruta_status_`, `null_thresholds_` | Shadow labels or shuffled-target cutoffs |
| `knockoff_w_`, `knockoff_threshold_` | Signed score contrasts and the threshold, possibly infinity |
| `fitted_estimator_` | A method's internal scoring model if available. It can have a different input layout, such as twice the original width. Fit a separate predictor on the transformed columns. |
| `extras_` | Method diagnostics including `null_distributions`, `boruta_hits`, `knockoff_diag_s` or `cpi_sample_deltas` where applicable |

<a id="two-stage"></a>

## TwoStageFeatureSelector

The defaults pair `stage1_method="null_importance"` with `stage2_method="knockoffs"`. Each method can instead be a configured `FeatureSelector`, which is cloned. Configure string methods through `stage1_estimator`, `stage2_estimator`, `stage1_backend`, `stage2_backend` and the dictionaries `stage1_params` and `stage2_params`.

- `stage1_keep_ratio=0.3` keeps a fraction of the highest-scoring columns, even when the first-stage mask would select fewer. With `None`, use the mask. `min_stage1_features=5` sets a floor capped at the original width.
- `sample_split="auto"` splits training rows 35/65 for second-stage knockoffs when at least 300 rows are available. A float in $(0,1)$ sets the fraction given to stage one, and `None` reuses rows.
- `task`, `enable_categorical`, `feature_types`, `preserve_dataframe`, `n_jobs` and `random_state` have the common meanings above.

Use `stage1_support_` to identify candidates, `stage1_` and `stage2_` for fitted selectors, and `effective_method_` for the resolved chain. In the full-width diagnostic arrays, screened-out columns receive score zero, p-value one and missing dispersion where those arrays exist. These entries are placeholders for untested columns.

<a id="synthetic"></a>

## Synthetic data

`make_collinear_synthetic` returns a numeric matrix, a one-dimensional response and a dictionary. The first `n_informative` columns generate the response through linear, sinusoidal, quadratic and interaction terms. Each of the next `n_redundant_collinear` columns is correlated with a signal by `rho`. The remaining columns are independent Gaussian noise.

The dictionary keys are `signal_indices`, `collinear_indices`, `noise_indices`, `feature_roles`, `rho` and `task`. The generator requires at least four signals and $0\leq\rho<1$. Use `task="classification"` for a binary response.

<a id="signatures"></a>

## Generated signatures

### skselect.select_features

```text
select_features(X, y, method='auto', *, estimator=None, backend='auto', task=None, X_val=None, y_val=None, fdr=0.1, alpha=0.05, max_features=None, min_features_to_select=0, preserve_dataframe=True, return_selector=False, n_jobs=-1, random_state=None, **kwargs)
```

### skselect.make_selection_pipeline

```text
make_selection_pipeline(estimator, *, method='auto', selector_estimator=None, backend='auto', fdr=0.1, alpha=0.05, min_features_to_select=1, max_features=None, n_jobs=-1, random_state=None, **selector_kwargs)
```

### skselect.FeatureSelector

```text
FeatureSelector(estimator=None, *, method='auto', backend='auto', task=None, importance_type='shap', scoring=None, n_iter=50, n_repeats=10, quantile=0.95, shadow_quantile=1.0, include_tentative=False, step=0.1, early_stopping_rounds=None, rfe_tolerance=0.0001, fdr=0.1, knockoff_solver='mvr', knockoff_offset=1, cpi_conditional_model='auto', nan_strategy='auto', alpha=0.05, p_adjust=None, threshold=None, val_fraction=0.25, min_features_to_select=0, max_features=None, enable_categorical=True, feature_types=None, preserve_dataframe=False, n_jobs=-1, random_state=None)
```

### skselect.XGBFeatureSelector

```text
XGBFeatureSelector(estimator=None, *, method='auto', task=None, importance_type='shap', scoring=None, n_iter=50, n_repeats=10, quantile=0.95, shadow_quantile=1.0, include_tentative=False, step=0.1, early_stopping_rounds=None, rfe_tolerance=0.0001, fdr=0.1, knockoff_solver='mvr', knockoff_offset=1, cpi_conditional_model='auto', nan_strategy='auto', alpha=0.05, p_adjust=None, threshold=None, val_fraction=0.25, min_features_to_select=0, max_features=None, enable_categorical=True, feature_types=None, preserve_dataframe=False, n_jobs=-1, random_state=None)
```

### skselect.LGBMFeatureSelector

```text
LGBMFeatureSelector(estimator=None, *, method='auto', task=None, importance_type='shap', scoring=None, n_iter=50, n_repeats=10, quantile=0.95, shadow_quantile=1.0, include_tentative=False, step=0.1, early_stopping_rounds=None, rfe_tolerance=0.0001, fdr=0.1, knockoff_solver='mvr', knockoff_offset=1, cpi_conditional_model='auto', nan_strategy='auto', alpha=0.05, p_adjust=None, threshold=None, val_fraction=0.25, min_features_to_select=0, max_features=None, enable_categorical=True, feature_types=None, preserve_dataframe=False, n_jobs=-1, random_state=None)
```

### skselect.TwoStageFeatureSelector

```text
TwoStageFeatureSelector(*, stage1_method='null_importance', stage2_method='knockoffs', stage1_estimator=None, stage2_estimator=None, stage1_backend='auto', stage2_backend='auto', stage1_keep_ratio=0.3, min_stage1_features=5, stage1_params=None, stage2_params=None, sample_split='auto', task=None, enable_categorical=True, feature_types=None, preserve_dataframe=False, n_jobs=-1, random_state=None)
```

### skselect.make_collinear_synthetic

```text
make_collinear_synthetic(n_samples=1200, n_features=80, n_informative=10, n_redundant_collinear=10, rho=0.9, task='regression', noise_std=0.5, random_state=42)
```
