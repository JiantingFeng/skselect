# Changelog

## 0.1.1

First release with public documentation and PyPI publishing support.

- Compare XGBoost's average split gain with conditional permutation importance using the same fitted trees and a matched column count.
- Compare seven strategies on four real datasets, including the full model, and download every fold's scores and selected columns.
- Browse the online documentation or extract the offline site. Both include accessible charts, Markdown pages and a full guide for coding agents.
- Find installation options, source code, documentation and issue reporting in the package metadata.

## 0.1.0

Initial release.

- Select features with a single function, a scikit-learn transformer or a two-stage pipeline.
- Use seven selection methods with scikit-learn, XGBoost and LightGBM. Inspect original decisions and the effect of minimum or maximum feature counts.
- Work with NumPy, pandas and Polars inputs. Reapply learned feature order and category mappings to new rows.
- Compare synthetic results from 990 selector fits and held-out performance on four real datasets.
- Read the offline English documentation with local equations, interactive selection frequencies and Markdown exports for agents. A Chinese quickstart is also included.
