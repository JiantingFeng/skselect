"""High-level one-line convenience functions for ``skselect``."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline

from .pipeline import TwoStageFeatureSelector
from .selector import FeatureSelector


def _make_selector(
    method: str,
    *,
    estimator: Any,
    backend: str,
    fdr: float,
    alpha: float,
    min_features_to_select: int,
    max_features: int | None,
    **options: Any,
) -> FeatureSelector | TwoStageFeatureSelector:
    """Route shared arguments to the final selector without mutating user dicts."""
    final: dict[str, Any] = {
        "fdr": fdr,
        "alpha": alpha,
        "min_features_to_select": min_features_to_select,
        "max_features": max_features,
    }
    if method == "two_stage":
        options.setdefault("stage1_backend", backend)
        options.setdefault("stage2_backend", backend)
        options.setdefault("stage2_estimator", estimator)
        options["stage2_params"] = {**final, **(options.get("stage2_params") or {})}
        return TwoStageFeatureSelector(**options)
    return FeatureSelector(
        estimator=estimator, backend=backend, method=method, **final, **options
    )


def select_features(
    X: Any,
    y: Any,
    method: str = "auto",
    *,
    estimator: Any | None = None,
    backend: str = "auto",
    task: str | None = None,
    X_val: Any | None = None,
    y_val: Any | None = None,
    fdr: float = 0.10,
    alpha: float = 0.05,
    max_features: int | None = None,
    min_features_to_select: int = 0,
    preserve_dataframe: bool = True,
    return_selector: bool = False,
    n_jobs: int = -1,
    random_state: int | None = None,
    **kwargs: Any,
) -> Any | tuple[Any, FeatureSelector | TwoStageFeatureSelector]:
    """One-line feature selection preserving Pandas/Polars DataFrames by default.

    Parameters
    ----------
    X : ndarray, pandas.DataFrame, or polars.DataFrame
        Training feature matrix.
    y : array-like
        1D target vector.
    method : str, default="auto"
        Selection algorithm: ``"auto"``, ``"gain"``, ``"permutation"``,
        ``"null_importance"``, ``"rfe"``, ``"boruta_shap"``, ``"knockoffs"``,
        ``"cpi"``, or ``"two_stage"``.
    estimator : object, optional
        Unfitted XGBoost, LightGBM, or scikit-learn estimator.
    backend : str, default="auto"
        Default backend when ``estimator is None``.
    task : str, optional
        ``"classification"`` or ``"regression"`` (inferred automatically).
    X_val, y_val : optional
        Validation split (required for ``method="permutation"``; optional for
        ``"rfe"`` and ``"cpi"``).
    fdr : float, default=0.10
        Target false discovery rate for ``"knockoffs"`` and ``"cpi"``.
    alpha : float, default=0.05
        Significance threshold for hypothesis tests.
    max_features : int, optional
        Upper cap on selected feature count.
    min_features_to_select : int, default=0
        Lower bound on selected feature count.
    preserve_dataframe : bool, default=True
        Preserve Pandas or Polars DataFrame type on output.
    return_selector : bool, default=False
        When ``True``, return ``(X_selected, fitted_selector)``.
    n_jobs : int, default=-1
        Outer parallelism worker count.
    random_state : int, optional
        Deterministic random seed.
    **kwargs : Any
        Additional keyword arguments forwarded to ``FeatureSelector`` or
        ``TwoStageFeatureSelector``.

    Returns
    -------
    X_selected or (X_selected, selector)
        Reduced feature matrix, optionally paired with the fitted selector.
    """
    selector = _make_selector(
        method,
        estimator=estimator,
        backend=backend,
        task=task,
        fdr=fdr,
        alpha=alpha,
        max_features=max_features,
        min_features_to_select=min_features_to_select,
        preserve_dataframe=preserve_dataframe,
        n_jobs=n_jobs,
        random_state=random_state,
        **kwargs,
    )
    X_selected = selector.fit_transform(X, y, X_val=X_val, y_val=y_val)
    if return_selector:
        return X_selected, selector
    return X_selected


def make_selection_pipeline(
    estimator: Any,
    *,
    method: str = "auto",
    selector_estimator: Any | None = None,
    backend: str = "auto",
    fdr: float = 0.10,
    alpha: float = 0.05,
    min_features_to_select: int = 1,
    max_features: int | None = None,
    n_jobs: int = -1,
    random_state: int | None = None,
    **selector_kwargs: Any,
) -> Pipeline:
    """Build a scikit-learn pipeline that fits selection within each training fold.

    Parameters
    ----------
    estimator : object
        Downstream XGBoost, LightGBM, or scikit-learn estimator.
    method : str, default="auto"
        Selection method, including ``"two_stage"`` for a two-stage selector.
    selector_estimator : object, optional
        Estimator used for feature selection (defaults to ``backend``).
    backend : str, default="auto"
        Default selection backend when ``selector_estimator is None``.
    fdr : float, default=0.10
        Target false discovery rate for ``"knockoffs"`` and ``"cpi"``.
    alpha : float, default=0.05
        Significance threshold for hypothesis tests.
    min_features_to_select : int, default=1
        Minimum number of columns requested for prediction. The default may
        add a column even if the raw selection is empty.
    max_features : int, optional
        Upper cap on selected feature count.
    n_jobs : int, default=-1
        Outer parallelism worker count for the selector step.
    random_state : int, optional
        Deterministic random seed for the selector step.
    **selector_kwargs : Any
        Additional parameters for the selector. For ``"two_stage"``, explicit
        stage settings take precedence over shared defaults.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline with steps ``[("select", selector), ("model", estimator)]``.
    """
    selector = _make_selector(
        method,
        estimator=selector_estimator,
        backend=backend,
        fdr=fdr,
        alpha=alpha,
        min_features_to_select=min_features_to_select,
        max_features=max_features,
        n_jobs=n_jobs,
        random_state=random_state,
        **selector_kwargs,
    )
    return Pipeline([("select", selector), ("model", estimator)])
