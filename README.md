# skselect

Select features inside each cross-validation fold. Compare correlated features with one interface for scikit-learn, XGBoost and LightGBM.

## Try it on ten columns

Run `uv sync --locked --no-dev` in the source directory, then `uv run --no-sync python`. The dataset ships with scikit-learn.

```python
from sklearn.datasets import load_diabetes
from skselect import select_features

X, y = load_diabetes(return_X_y=True)
X_kept, selector = select_features(
    X, y, task="regression", backend="sklearn",
    random_state=42, return_selector=True,
)
print(X.shape, X_kept.shape)
print(selector.report(top_n=5))
```

`X_kept` contains the selected columns. Call `selector.transform(X_new)` to apply the same selection to new rows. To estimate performance on unseen data, start with the [cross-validation recipe](quickstart.md#pipeline).

## What do you want to learn?

| Question | Where to start |
| --- | --- |
| How much does a score drop when I shuffle a column? | [Permutation importance](methods.md#permutation) |
| Does a column add predictive information given the others? | [Conditional permutation importance](methods.md#cpi) |
| Why did Knockoff+ return no columns? | [Thresholds and minimum discoveries](methods.md#knockoffs) |
| Which parameters can I tune inside a pipeline? | [API reference](api_reference.md) |
| How often do correlated proxies survive? | [Benchmarks and uncertainty](benchmarks.md) |
| What happens on real data? | [Diabetes, Wisconsin, Sonar and Ozone](real_data.md) |
| Can a coding agent use the docs offline? | [Plain Markdown and examples](agents.md) |

## Reading the chart

Each signal has a correlated proxy. Only the signals enter the synthetic response. Switch methods or change the correlation ρ to see how often each member of a pair was selected in 12 runs. Focus a pair for its exact counts. The experiment also includes 60 noise columns, omitted from the chart. The [benchmark report](benchmarks.md) accounts for all 80 columns when estimating the false discovery rate.

## Documentation

[Quickstart](quickstart.md) · [Real data](real_data.md) · [Methods](methods.md) · [API](api_reference.md) · [Benchmarks](benchmarks.md) · [References](references.md) · [For agents](agents.md)
