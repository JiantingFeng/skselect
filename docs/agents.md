# Using skselect with coding agents

Read [llms.txt](../llms.txt) to choose a page. The built site includes `llms-full.txt` for the complete English guide. Each page has a Markdown companion with code fences, LaTeX and relative links. The build expands API directives into signatures from the installed package.

## Before fitting

1. Install with `python -m pip install skselect` or `uv add skselect`. To request a specific backend, use `"skselect[xgboost]"` or `"skselect[lightgbm]"`. No network access is needed to run the bundled example below after installation.
2. Pass a dense, two-dimensional matrix or a table with unique column names and a one-dimensional target. Specify `task="regression"` for integer-valued regression targets. The selector encodes class labels internally.
3. Keep test rows out of feature selection. Use `make_selection_pipeline` for evaluation, and `select_features` to explore a training set.
4. Record the split, software versions, seed, `backend_`, `effective_method_`, selected names and assumptions. For two stages, read `stage1_.backend_` and `stage2_.backend_`.

## Check the return contract

```python
import numpy as np
import skselect
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
X_small, sel = skselect.select_features(
    X, y, method="gain", backend="sklearn", task="regression",
    random_state=42, return_selector=True,
)
assert sel.get_support().dtype == np.bool_
assert sel.get_support().shape == (X.shape[1],)
assert X_small.shape == (len(y), sel.n_features_selected_)
assert sel.selected_features_ == sel.get_feature_names_out().tolist()
print(skselect.__version__, sel.backend_, sel.effective_method_)
print(sel.report(top_n=5))
```

## Troubleshooting

| Symptom or request | Action |
| --- | --- |
| `FeatureSelector("cpi")` raises a type error | Use `FeatureSelector(method="cpi")`. The first positional argument is the estimator. |
| Permutation selection fails | Pass both `X_val` and `y_val` during fitting. |
| Zero columns survive | Check `raw_support_` and the cutoff. If prediction requires a minimum, disclose any columns added by that constraint. |
| `knockoffs_plus` is rejected | This is a benchmark label. Use `method="knockoffs", knockoff_offset=1`. |
| Two stages are needed | Use `TwoStageFeatureSelector(...)` or `method="two_stage"` in the convenience functions. |
| Native SHAP scores are required | Choose XGBoost or LightGBM. Other estimators use alternative importance measures. |
| NaNs reach the final model | Add an imputer to the prediction step if needed. Internal imputation only serves selection. |
| A formal FDR claim is requested | Check the [assumptions](methods.md) and [empirical evidence](benchmarks.md). A configured target is insufficient evidence. |

## Inspect the evidence

- [Public API](api_reference.md) covers parameters, attributes and return values.
- [Paired gain comparisons](gain_comparison.md) distinguish average gain from total gain, match the selected column count and show held-out results for four datasets.
- [Per-run results](../benchmarks/results/replicates.jsonl) use zero-based indices in `selected`. The per-run field `fdr` stores the false discovery proportion (FDP).
- [Summary data](../benchmarks/results/benchmark_results.json) contain versions, means and Monte Carlo standard errors.
- [References](references.md) explain how the implementation relates to the papers. [BibTeX](references.bib) is available for citation managers.
