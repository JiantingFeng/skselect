"""Unified scikit-learn compatible feature selectors for GBDT and sklearn."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted

from ._adapters import _DataAdapter, _to_1d_array
from ._backends import _encode_target, _infer_task, _prepare_estimator
from ._methods_basic import (
    _MethodResult,
    _run_gain,
    _run_null_importance,
    _run_permutation,
    _run_rfe,
    _split_train_val,
)
from ._methods_stat import _run_boruta_shap, _run_cpi, _run_knockoffs

_SUPPORTED_METHODS = (
    "auto",
    "gain",
    "permutation",
    "null_importance",
    "rfe",
    "boruta_shap",
    "knockoffs",
    "cpi",
)


def _get_output_mode(estimator: BaseEstimator) -> str | None:
    """Read sklearn ``set_output(transform=...)`` configuration safely."""
    cfg = getattr(estimator, "_sklearn_output_config", None)
    if isinstance(cfg, dict):
        mode = cfg.get("transform")
        if mode in ("pandas", "polars"):
            return str(mode)
    return None


def _apply_cardinality_bounds(
    support: np.ndarray,
    importances: np.ndarray,
    *,
    min_features_to_select: int,
    max_features: int | None,
) -> np.ndarray:
    """Enforce optional min/max feature count bounds on a boolean mask."""
    out = np.asarray(support, dtype=bool).copy()
    n_features = out.size
    if max_features is not None and int(np.sum(out)) > max_features:
        selected = np.flatnonzero(out)
        top_local = np.argsort(importances[selected])[::-1][:max_features]
        out = np.zeros(n_features, dtype=bool)
        out[selected[top_local]] = True

    if min_features_to_select > 0 and int(np.sum(out)) < min_features_to_select:
        target = min(min_features_to_select, n_features)
        remaining = np.flatnonzero(~out)
        need = target - int(np.sum(out))
        top_add = remaining[np.argsort(importances[remaining])[::-1][:need]]
        out[top_add] = True
    return out


def _build_summary(
    feature_names: np.ndarray,
    support: np.ndarray,
    importances: np.ndarray,
    importances_std: np.ndarray | None,
    p_values: np.ndarray | None,
    p_values_adj: np.ndarray | None,
    ranking: np.ndarray | None,
    boruta_status: np.ndarray | None,
) -> Any:
    """Return a summary DataFrame when pandas is installed, else list of dicts."""
    rows: list[dict[str, Any]] = []
    for idx in range(len(feature_names)):
        row: dict[str, Any] = {
            "feature": str(feature_names[idx]),
            "selected": bool(support[idx]),
            "importance": float(importances[idx]),
            "importance_std": (
                None if importances_std is None else float(importances_std[idx])
            ),
            "p_value": None if p_values is None else float(p_values[idx]),
            "p_value_adj": None if p_values_adj is None else float(p_values_adj[idx]),
            "ranking": None if ranking is None else int(ranking[idx]),
        }
        if boruta_status is not None:
            row["status"] = str(boruta_status[idx])
        rows.append(row)

    rows.sort(key=lambda r: (not r["selected"], -r["importance"]))
    try:
        pd = importlib.import_module("pandas")
    except ImportError:
        return rows
    return pd.DataFrame(rows)


def _format_report(
    *,
    title: str,
    method: str,
    backend: str | None,
    task: str,
    feature_names: np.ndarray,
    support: np.ndarray,
    importances: np.ndarray,
    importances_std: np.ndarray | None,
    p_values_adj: np.ndarray | None,
    boruta_status: np.ndarray | None,
    top_n: int | None = 20,
) -> str:
    """Format a pure-Python aligned text summary report (no pandas required)."""
    n_total = len(feature_names)
    n_sel = int(np.sum(support))
    order = sorted(
        range(n_total),
        key=lambda i: (not bool(support[i]), -float(importances[i])),
    )
    if top_n is not None:
        order = order[: max(0, int(top_n))]

    header_parts = [f"{title}", f"method={method}"]
    if backend is not None:
        header_parts.append(f"backend={backend}")
    header_parts.append(f"task={task}")
    header_parts.append(f"selected={n_sel}/{n_total}")

    lines = [" | ".join(header_parts)]
    col_header = (
        f"{'Rank':>4}  {'Feature':<24} {'Sel':<5} "
        f"{'Importance':>12} {'Std':>10} {'P-adj':>10}"
    )
    if boruta_status is not None:
        col_header += f"  {'Status':<10}"
    lines.append(col_header)
    lines.append("-" * len(col_header))

    for rank, idx in enumerate(order, start=1):
        name = str(feature_names[idx])
        if len(name) > 24:
            name = name[:21] + "..."
        sel_mark = "YES" if bool(support[idx]) else "no"
        imp_str = f"{float(importances[idx]):12.5f}"
        if importances_std is not None and np.isfinite(importances_std[idx]):
            std_str = f"{float(importances_std[idx]):10.5f}"
        else:
            std_str = f"{'-':>10}"
        if p_values_adj is not None and np.isfinite(p_values_adj[idx]):
            p_str = f"{float(p_values_adj[idx]):10.4g}"
        else:
            p_str = f"{'-':>10}"
        line = f"{rank:>4}  {name:<24} {sel_mark:<5} {imp_str} {std_str} {p_str}"
        if boruta_status is not None:
            line += f"  {str(boruta_status[idx]):<10}"
        lines.append(line)

    if top_n is not None and n_total > len(order):
        lines.append(f"... ({n_total - len(order)} more features omitted)")
    return "\n".join(lines)


def _plot_importance(
    *,
    feature_names: np.ndarray,
    support: np.ndarray,
    importances: np.ndarray,
    importances_std: np.ndarray | None,
    threshold: float | None = None,
    top_n: int = 20,
    ax: Any | None = None,
    title: str | None = None,
) -> Any:
    """Plot horizontal feature importance bar chart using optional matplotlib."""
    try:
        plt = importlib.import_module("matplotlib.pyplot")
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plot_importance(). "
            "Install with `pip install skselect[plotting]` or `pip install matplotlib`."
        ) from exc

    n_total = len(feature_names)
    k = min(max(1, int(top_n)), n_total)
    order = np.argsort(np.abs(importances))[::-1][:k]
    order = order[::-1]  # Largest bar on top.

    vals = importances[order]
    labels = [str(feature_names[int(i)]) for i in order]
    colors = ["#2563eb" if bool(support[int(i)]) else "#94a3b8" for i in order]
    xerr: np.ndarray | None = None
    if importances_std is not None:
        raw_err = np.asarray(importances_std[order], dtype=np.float64)
        if np.any(np.isfinite(raw_err)):
            xerr = np.where(np.isfinite(raw_err), np.maximum(raw_err, 0.0), 0.0)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3.5, 0.32 * k + 1.2)))
    y_pos = np.arange(k)
    ax.barh(y_pos, vals, xerr=xerr, color=colors, alpha=0.9, capsize=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Importance Score")
    ax.set_title(title or "Feature Selection Importance (blue=selected, gray=dropped)")
    if threshold is not None and np.isfinite(threshold):
        ax.axvline(float(threshold), color="#dc2626", linestyle="--", linewidth=1.2)
    return ax


class FeatureSelector(SelectorMixin, BaseEstimator):
    """Unified, self-contained feature selector for XGBoost, LightGBM, and sklearn.

    Parameters
    ----------
    estimator : object, optional
        Unfitted XGBoost, LightGBM, or scikit-learn estimator. Cloned via
        ``sklearn.base.clone`` so the passed instance is never mutated. When
        ``None``, a regularized default model is created for ``backend``.
    method : str, default="auto"
        One of ``"auto"``, ``"gain"``, ``"permutation"``, ``"null_importance"``,
        ``"rfe"``, ``"boruta_shap"``, ``"knockoffs"``, or ``"cpi"``.
        When ``"auto"``, uses ``"cpi"`` for ``P <= 80`` features and an internal
        fast ``gain -> cpi`` two-stage screen for ``P > 80`` features.
    backend : str, default="auto"
        Backend used when ``estimator is None``: ``"auto"``, ``"xgboost"``,
        ``"lightgbm"``, or ``"sklearn"``.
    task : str, optional
        ``"classification"`` or ``"regression"``. Inferred automatically when
        ``None``.
    importance_type : str, default="shap"
        Importance metric for ``null_importance``, ``rfe``, ``boruta_shap``,
        and ``knockoffs``: ``"shap"`` or ``"gain"``. XGBoost and LightGBM
        provide native TreeSHAP. Other estimators use their available scores.
    scoring : str or callable, optional
        Higher-is-better metric for ``permutation`` and ``rfe``. Defaults to
        ``"neg_log_loss"`` (classification) or ``"neg_root_mean_squared_error"``
        (regression).
    n_iter : int, default=50
        Number of Monte Carlo rounds for ``null_importance`` and
        ``boruta_shap``.
    n_repeats : int, default=10
        Number of permutation repeats per feature for ``permutation`` and
        ``cpi``.
    quantile : float, default=0.95
        Cutoff quantile for ``null_importance``.
    shadow_quantile : float, default=1.0
        Shadow importance quantile baseline for ``boruta_shap`` (``1.0`` = max
        shadow importance; ``0.99`` = 99th percentile).
    include_tentative : bool, default=False
        Whether ``boruta_shap`` includes ``"Tentative"`` features in
        ``support_``.
    step : int or float, default=0.1
        Pruning step size for ``rfe`` (fraction in ``(0, 1)`` or integer count).
    early_stopping_rounds : int, optional
        Optional early stopping patience per round in ``rfe``.
    rfe_tolerance : float, default=1e-4
        Parsimony tolerance for selecting the smallest ``rfe`` subset within
        ``max_score - rfe_tolerance``.
    fdr : float, default=0.1
        Target false discovery rate for ``knockoffs`` and BH-adjusted ``cpi``.
    knockoff_solver : str, default="mvr"
        In-house second-order Gaussian knockoff solver: ``"mvr"``, ``"sdp"``,
        or ``"equi"``.
    knockoff_offset : int, default=1
        ``1`` for Knockoff+ or ``0`` for Knockoff. The estimated Gaussian
        feature distribution makes the FDR target approximate.
    cpi_conditional_model : str or BaseEstimator, default="auto"
        Conditional model for ``cpi``: ``"auto"`` (in-house SVD-GCV Ridge for
        clean numeric data, shallow tree fallback when NaNs/categoricals exist),
        ``"ridge"``, ``"tree"``, ``"xgb"``, ``"lgbm"``, ``"sklearn"``, or a
        custom scikit-learn estimator.
    nan_strategy : str, default="auto"
        Strategy for ``NaN`` handling in ``cpi``: ``"auto"``,
        ``"tree_fallback"``, or ``"impute"``.
    alpha : float, default=0.05
        Significance threshold for hypothesis tests (``permutation``,
        ``boruta_shap``, and non-BH ``cpi``).
    p_adjust : str or None, default=None
        Multiple-testing correction (``"bh"``, ``"bonferroni"``, or ``"none"``).
        Defaults to ``"bonferroni"`` for ``boruta_shap`` and ``"bh"`` otherwise.
    threshold : float, optional
        Optional explicit importance threshold override.
    val_fraction : float, default=0.25
        Internal validation split ratio when ``X_val``/``y_val`` are omitted in
        ``rfe`` and ``cpi``.
    min_features_to_select : int, default=0
        Minimum number of selected features, capped by the input width.
    max_features : int, optional
        Maximum selected features retained after fitting.
    enable_categorical : bool, default=True
        Enable native categorical feature encoding and backend handling.
    feature_types : sequence of str, optional
        Explicit per-feature type markers (``"q"`` or ``"c"``).
    preserve_dataframe : bool, default=False
        When ``True``, preserve Pandas / Polars DataFrame return type in
        ``transform``.
    n_jobs : int, default=-1
        Outer parallelism worker count (inner estimators are locked to 1
        thread to prevent oversubscription).
    random_state : int, optional
        Deterministic seed controlling all stochastic components.
    """

    def __init__(
        self,
        estimator: Any | None = None,
        *,
        method: str = "auto",
        backend: str = "auto",
        task: str | None = None,
        importance_type: str = "shap",
        scoring: str | Callable[..., float] | None = None,
        n_iter: int = 50,
        n_repeats: int = 10,
        quantile: float = 0.95,
        shadow_quantile: float = 1.0,
        include_tentative: bool = False,
        step: int | float = 0.1,
        early_stopping_rounds: int | None = None,
        rfe_tolerance: float = 1e-4,
        fdr: float = 0.1,
        knockoff_solver: str = "mvr",
        knockoff_offset: int = 1,
        cpi_conditional_model: str | Any = "auto",
        nan_strategy: str = "auto",
        alpha: float = 0.05,
        p_adjust: str | None = None,
        threshold: float | None = None,
        val_fraction: float = 0.25,
        min_features_to_select: int = 0,
        max_features: int | None = None,
        enable_categorical: bool = True,
        feature_types: Sequence[str] | None = None,
        preserve_dataframe: bool = False,
        n_jobs: int = -1,
        random_state: int | None = None,
    ) -> None:
        self.estimator = estimator
        self.method = method
        self.backend = backend
        self.task = task
        self.importance_type = importance_type
        self.scoring = scoring
        self.n_iter = n_iter
        self.n_repeats = n_repeats
        self.quantile = quantile
        self.shadow_quantile = shadow_quantile
        self.include_tentative = include_tentative
        self.step = step
        self.early_stopping_rounds = early_stopping_rounds
        self.rfe_tolerance = rfe_tolerance
        self.fdr = fdr
        self.knockoff_solver = knockoff_solver
        self.knockoff_offset = knockoff_offset
        self.cpi_conditional_model = cpi_conditional_model
        self.nan_strategy = nan_strategy
        self.alpha = alpha
        self.p_adjust = p_adjust
        self.threshold = threshold
        self.val_fraction = val_fraction
        self.min_features_to_select = min_features_to_select
        self.max_features = max_features
        self.enable_categorical = enable_categorical
        self.feature_types = feature_types
        self.preserve_dataframe = preserve_dataframe
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(
        self,
        X: Any,
        y: Any,
        X_val: Any | None = None,
        y_val: Any | None = None,
        **fit_params: Any,
    ) -> FeatureSelector:
        """Fit the selector and compute ``support_`` and importance statistics."""
        if isinstance(self.estimator, str):
            raise TypeError(
                "First positional argument to FeatureSelector is `estimator`, not "
                "`method`. Use `FeatureSelector(method=...)` or "
                "`select_features(X, y, method=...)`."
            )
        if self.method not in _SUPPORTED_METHODS:
            raise ValueError(
                f"Unknown `method`={self.method!r}. Expected one of "
                f"{_SUPPORTED_METHODS}."
            )
        if (X_val is None) != (y_val is None):
            raise ValueError(
                "`X_val` and `y_val` must either both be provided or both be None."
            )
        if self.min_features_to_select < 0 or (
            self.max_features is not None
            and self.max_features < self.min_features_to_select
        ):
            raise ValueError("Require 0 <= min_features_to_select <= max_features.")
        if not 0 < self.fdr <= 1 or not 0 < self.alpha <= 1:
            raise ValueError("`fdr` and `alpha` must be in (0, 1].")

        adapter = _DataAdapter()
        X_arr = adapter.fit_transform(X, feature_types=self.feature_types)
        y_raw = _to_1d_array(y)
        if X_arr.shape[0] != y_raw.shape[0]:
            raise ValueError(
                f"`X` rows ({X_arr.shape[0]}) do not match `y` ({y_raw.shape[0]})."
            )

        X_val_arr = None if X_val is None else adapter.transform_X(X_val)
        y_val_raw = None if y_val is None else _to_1d_array(y_val)
        if X_val_arr is not None and y_val_raw is not None:
            if X_val_arr.shape[0] != y_val_raw.shape[0]:
                raise ValueError(
                    f"`X_val` rows ({X_val_arr.shape[0]}) do not match `y_val` "
                    f"({y_val_raw.shape[0]})."
                )

        task = _infer_task(y_raw, self.estimator, self.task)
        is_clf = task == "classification"
        y_enc, y_val_enc, label_encoder = _encode_target(y_raw, y_val_raw, is_clf)
        # Hold out validation rows before a wide auto screen can see their labels.
        if X_val_arr is None and self.method in ("auto", "cpi", "rfe"):
            train, valid, y_enc, y_val_enc = _split_train_val(
                np.arange(len(y_enc)),
                y_enc,
                is_clf,
                self.val_fraction,
                self.random_state,
            )
            X_arr, X_val_arr = X_arr[train], X_arr[valid]
            if fit_params.get("sample_weight") is not None:
                fit_params["sample_weight"] = np.asarray(fit_params["sample_weight"])[
                    train
                ]
        base_est, resolved_backend = _prepare_estimator(
            self.estimator,
            self.backend,
            is_clf,
            random_state=self.random_state,
        )
        p_adjust_eff = (
            ("bonferroni" if self.method == "boruta_shap" else "bh")
            if self.p_adjust is None
            else self.p_adjust
        )

        result, effective_method = self._dispatch_method(
            X_arr,
            y_enc,
            X_val_arr,
            y_val_enc,
            base_est,
            is_clf,
            adapter,
            p_adjust_eff,
            fit_params if fit_params else None,
        )
        support = _apply_cardinality_bounds(
            result.support,
            result.importances,
            min_features_to_select=self.min_features_to_select,
            max_features=self.max_features,
        )

        self.adapter_ = adapter
        self.task_ = task
        self.backend_ = resolved_backend
        self.effective_method_ = effective_method
        self.label_encoder_ = label_encoder
        self.feature_names_in_ = adapter.feature_names_in_
        self.n_features_in_ = adapter.n_features_in_
        self.support_ = support
        self.raw_support_ = result.support
        self.importances_ = result.importances
        self.importances_std_ = result.importances_std
        self.p_values_ = result.p_values
        self.p_values_adj_ = result.p_values_adj
        self.ranking_ = result.ranking
        self.fitted_estimator_ = result.fitted_estimator
        self.extras_ = result.extras

        # Convenience attributes matching method-specific expectations.
        self.rfe_history_ = result.extras.get("rfe_history")
        self.boruta_status_ = result.extras.get("boruta_status")
        self.knockoff_w_ = result.extras.get("knockoff_w")
        self.knockoff_threshold_ = result.extras.get("knockoff_threshold")
        self.null_thresholds_ = result.extras.get("null_thresholds")
        return self

    def _dispatch_method(
        self,
        X_arr: np.ndarray,
        y_enc: np.ndarray,
        X_val_arr: np.ndarray | None,
        y_val_enc: np.ndarray | None,
        base_est: Any,
        is_clf: bool,
        adapter: _DataAdapter,
        p_adjust_eff: str,
        fit_params: dict[str, Any] | None,
    ) -> tuple[_MethodResult, str]:
        if self.method == "auto":
            n_features = X_arr.shape[1]
            if n_features <= 80:
                res = _run_cpi(
                    X_arr,
                    y_enc,
                    X_val_arr,
                    y_val_enc,
                    base_est,
                    is_clf,
                    cpi_conditional_model=self.cpi_conditional_model,
                    nan_strategy=self.nan_strategy,
                    n_repeats=self.n_repeats,
                    fdr=self.fdr,
                    alpha=self.alpha,
                    p_adjust=p_adjust_eff,
                    threshold=self.threshold,
                    val_fraction=self.val_fraction,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state,
                    feature_types=adapter.feature_types_,
                    is_categorical=adapter.is_categorical_,
                    enable_categorical=self.enable_categorical,
                    fit_params=fit_params,
                )
                return res, "cpi"

            s1_res = _run_gain(
                X_arr,
                y_enc,
                base_est,
                feature_types=adapter.feature_types_,
                enable_categorical=self.enable_categorical,
                fit_params=fit_params,
            )
            k_keep = min(n_features, max(30, int(round(0.35 * n_features))))
            keep_idx = np.sort(np.argsort(s1_res.importances)[::-1][:k_keep])
            sub_ft = adapter.subset_feature_types(keep_idx.tolist())
            sub_cat = adapter.is_categorical_[keep_idx]
            X_sub = X_arr[:, keep_idx]
            X_val_sub = None if X_val_arr is None else X_val_arr[:, keep_idx]
            s2_res = _run_cpi(
                X_sub,
                y_enc,
                X_val_sub,
                y_val_enc,
                base_est,
                is_clf,
                cpi_conditional_model=self.cpi_conditional_model,
                nan_strategy=self.nan_strategy,
                n_repeats=self.n_repeats,
                fdr=self.fdr,
                alpha=self.alpha,
                p_adjust=p_adjust_eff,
                threshold=self.threshold,
                val_fraction=self.val_fraction,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                feature_types=sub_ft,
                is_categorical=sub_cat,
                enable_categorical=self.enable_categorical,
                fit_params=fit_params,
            )
            full_support = np.zeros(n_features, dtype=bool)
            full_support[keep_idx[s2_res.support]] = True
            full_imp = np.zeros(n_features, dtype=np.float64)
            full_imp[keep_idx] = s2_res.importances
            full_std: np.ndarray | None = None
            if s2_res.importances_std is not None:
                full_std = np.full(n_features, np.nan, dtype=np.float64)
                full_std[keep_idx] = s2_res.importances_std
            full_p: np.ndarray | None = None
            if s2_res.p_values is not None:
                full_p = np.ones(n_features, dtype=np.float64)
                full_p[keep_idx] = s2_res.p_values
            full_p_adj: np.ndarray | None = None
            if s2_res.p_values_adj is not None:
                full_p_adj = np.ones(n_features, dtype=np.float64)
                full_p_adj[keep_idx] = s2_res.p_values_adj
            return (
                _MethodResult(
                    support=full_support,
                    importances=full_imp,
                    importances_std=full_std,
                    p_values=full_p,
                    p_values_adj=full_p_adj,
                    fitted_estimator=s2_res.fitted_estimator,
                    extras={"stage1_keep_indices": keep_idx, **s2_res.extras},
                ),
                "two_stage_cpi",
            )
        if self.method == "gain":
            return (
                _run_gain(
                    X_arr,
                    y_enc,
                    base_est,
                    feature_types=adapter.feature_types_,
                    enable_categorical=self.enable_categorical,
                    threshold=self.threshold,
                    fit_params=fit_params,
                ),
                "gain",
            )
        if self.method == "permutation":
            return (
                _run_permutation(
                    X_arr,
                    y_enc,
                    X_val_arr,
                    y_val_enc,
                    base_est,
                    is_clf,
                    scoring=self.scoring,
                    n_repeats=self.n_repeats,
                    alpha=self.alpha,
                    p_adjust=p_adjust_eff,
                    threshold=self.threshold,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state,
                    feature_types=adapter.feature_types_,
                    enable_categorical=self.enable_categorical,
                    fit_params=fit_params,
                ),
                "permutation",
            )
        if self.method == "null_importance":
            return (
                _run_null_importance(
                    X_arr,
                    y_enc,
                    base_est,
                    importance_type=self.importance_type,
                    n_iter=self.n_iter,
                    quantile=self.quantile,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state,
                    feature_types=adapter.feature_types_,
                    enable_categorical=self.enable_categorical,
                    fit_params=fit_params,
                ),
                "null_importance",
            )
        if self.method == "rfe":
            return (
                _run_rfe(
                    X_arr,
                    y_enc,
                    X_val_arr,
                    y_val_enc,
                    base_est,
                    is_clf,
                    importance_type=self.importance_type,
                    scoring=self.scoring,
                    step=self.step,
                    min_features_to_select=max(1, self.min_features_to_select),
                    early_stopping_rounds=self.early_stopping_rounds,
                    val_fraction=self.val_fraction,
                    rfe_tolerance=self.rfe_tolerance,
                    random_state=self.random_state,
                    feature_types=adapter.feature_types_,
                    enable_categorical=self.enable_categorical,
                    fit_params=fit_params,
                ),
                "rfe",
            )
        if self.method == "boruta_shap":
            return (
                _run_boruta_shap(
                    X_arr,
                    y_enc,
                    base_est,
                    importance_type=self.importance_type,
                    n_iter=self.n_iter,
                    shadow_quantile=self.shadow_quantile,
                    alpha=self.alpha,
                    p_adjust=p_adjust_eff,
                    include_tentative=self.include_tentative,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state,
                    feature_types=adapter.feature_types_,
                    enable_categorical=self.enable_categorical,
                    fit_params=fit_params,
                ),
                "boruta_shap",
            )
        if self.method == "knockoffs":
            return (
                _run_knockoffs(
                    X_arr,
                    y_enc,
                    base_est,
                    importance_type=self.importance_type,
                    fdr=self.fdr,
                    knockoff_solver=self.knockoff_solver,
                    knockoff_offset=self.knockoff_offset,
                    random_state=self.random_state,
                    feature_types=adapter.feature_types_,
                    enable_categorical=self.enable_categorical,
                    is_categorical=adapter.is_categorical_,
                    n_categories=adapter.n_categories_,
                    fit_params=fit_params,
                ),
                "knockoffs",
            )
        return (
            _run_cpi(
                X_arr,
                y_enc,
                X_val_arr,
                y_val_enc,
                base_est,
                is_clf,
                cpi_conditional_model=self.cpi_conditional_model,
                nan_strategy=self.nan_strategy,
                n_repeats=self.n_repeats,
                fdr=self.fdr,
                alpha=self.alpha,
                p_adjust=p_adjust_eff,
                threshold=self.threshold,
                val_fraction=self.val_fraction,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                feature_types=adapter.feature_types_,
                is_categorical=adapter.is_categorical_,
                enable_categorical=self.enable_categorical,
                fit_params=fit_params,
            ),
            "cpi",
        )

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_")
        return np.asarray(self.support_, dtype=bool)

    def transform(self, X: Any) -> Any:
        """Reduce ``X`` to selected features (supports NumPy, Pandas, Polars)."""
        check_is_fitted(self, "support_")
        return self.adapter_.subset_output(
            X,
            self.support_,
            preserve_dataframe=self.preserve_dataframe,
            sklearn_output=_get_output_mode(self),
        )

    def fit_transform(
        self,
        X: Any,
        y: Any | None = None,
        X_val: Any | None = None,
        y_val: Any | None = None,
        **fit_params: Any,
    ) -> Any:
        """Fit the selector and transform ``X`` in a single call."""
        return self.fit(X, y, X_val=X_val, y_val=y_val, **fit_params).transform(X)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        """Return selected output feature names."""
        check_is_fitted(self, "support_")
        names = (
            self.feature_names_in_
            if input_features is None
            else np.asarray(list(input_features), dtype=object)
        )
        return np.asarray(names[self.support_], dtype=object)

    @property
    def selected_features_(self) -> list[str]:
        """List of names of selected features."""
        check_is_fitted(self, "support_")
        return [str(name) for name in self.feature_names_in_[self.support_]]

    @property
    def dropped_features_(self) -> list[str]:
        """List of names of dropped features."""
        check_is_fitted(self, "support_")
        return [str(name) for name in self.feature_names_in_[~self.support_]]

    @property
    def n_features_selected_(self) -> int:
        """Number of selected features."""
        check_is_fitted(self, "support_")
        return int(np.sum(self.support_))

    def summary(self) -> Any:
        """Return a structured report of scores, p-values, and selection status."""
        check_is_fitted(self, "support_")
        return _build_summary(
            self.feature_names_in_,
            self.support_,
            self.importances_,
            self.importances_std_,
            self.p_values_,
            self.p_values_adj_,
            self.ranking_,
            self.boruta_status_,
        )

    def report(self, top_n: int | None = 20) -> str:
        """Return a readable plain-text table summarizing feature selection."""
        check_is_fitted(self, "support_")
        return _format_report(
            title=self.__class__.__name__,
            method=self.effective_method_,
            backend=self.backend_,
            task=self.task_,
            feature_names=self.feature_names_in_,
            support=self.support_,
            importances=self.importances_,
            importances_std=self.importances_std_,
            p_values_adj=self.p_values_adj_,
            boruta_status=self.boruta_status_,
            top_n=top_n,
        )

    def plot_importance(
        self,
        top_n: int = 20,
        ax: Any | None = None,
        title: str | None = None,
    ) -> Any:
        """Plot a horizontal bar chart of feature importances (requires matplotlib)."""
        check_is_fitted(self, "support_")
        return _plot_importance(
            feature_names=self.feature_names_in_,
            support=self.support_,
            importances=self.importances_,
            importances_std=self.importances_std_,
            threshold=self.knockoff_threshold_,
            top_n=top_n,
            ax=ax,
            title=title,
        )


class XGBFeatureSelector(FeatureSelector):
    """Convenience ``FeatureSelector`` defaulting to the XGBoost backend."""

    def __init__(
        self,
        estimator: Any | None = None,
        *,
        method: str = "auto",
        task: str | None = None,
        importance_type: str = "shap",
        scoring: str | Callable[..., float] | None = None,
        n_iter: int = 50,
        n_repeats: int = 10,
        quantile: float = 0.95,
        shadow_quantile: float = 1.0,
        include_tentative: bool = False,
        step: int | float = 0.1,
        early_stopping_rounds: int | None = None,
        rfe_tolerance: float = 1e-4,
        fdr: float = 0.1,
        knockoff_solver: str = "mvr",
        knockoff_offset: int = 1,
        cpi_conditional_model: str | Any = "auto",
        nan_strategy: str = "auto",
        alpha: float = 0.05,
        p_adjust: str | None = None,
        threshold: float | None = None,
        val_fraction: float = 0.25,
        min_features_to_select: int = 0,
        max_features: int | None = None,
        enable_categorical: bool = True,
        feature_types: Sequence[str] | None = None,
        preserve_dataframe: bool = False,
        n_jobs: int = -1,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            estimator=estimator,
            method=method,
            backend="xgboost",
            task=task,
            importance_type=importance_type,
            scoring=scoring,
            n_iter=n_iter,
            n_repeats=n_repeats,
            quantile=quantile,
            shadow_quantile=shadow_quantile,
            include_tentative=include_tentative,
            step=step,
            early_stopping_rounds=early_stopping_rounds,
            rfe_tolerance=rfe_tolerance,
            fdr=fdr,
            knockoff_solver=knockoff_solver,
            knockoff_offset=knockoff_offset,
            cpi_conditional_model=cpi_conditional_model,
            nan_strategy=nan_strategy,
            alpha=alpha,
            p_adjust=p_adjust,
            threshold=threshold,
            val_fraction=val_fraction,
            min_features_to_select=min_features_to_select,
            max_features=max_features,
            enable_categorical=enable_categorical,
            feature_types=feature_types,
            preserve_dataframe=preserve_dataframe,
            n_jobs=n_jobs,
            random_state=random_state,
        )


class LGBMFeatureSelector(FeatureSelector):
    """Convenience ``FeatureSelector`` defaulting to the LightGBM backend."""

    def __init__(
        self,
        estimator: Any | None = None,
        *,
        method: str = "auto",
        task: str | None = None,
        importance_type: str = "shap",
        scoring: str | Callable[..., float] | None = None,
        n_iter: int = 50,
        n_repeats: int = 10,
        quantile: float = 0.95,
        shadow_quantile: float = 1.0,
        include_tentative: bool = False,
        step: int | float = 0.1,
        early_stopping_rounds: int | None = None,
        rfe_tolerance: float = 1e-4,
        fdr: float = 0.1,
        knockoff_solver: str = "mvr",
        knockoff_offset: int = 1,
        cpi_conditional_model: str | Any = "auto",
        nan_strategy: str = "auto",
        alpha: float = 0.05,
        p_adjust: str | None = None,
        threshold: float | None = None,
        val_fraction: float = 0.25,
        min_features_to_select: int = 0,
        max_features: int | None = None,
        enable_categorical: bool = True,
        feature_types: Sequence[str] | None = None,
        preserve_dataframe: bool = False,
        n_jobs: int = -1,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            estimator=estimator,
            method=method,
            backend="lightgbm",
            task=task,
            importance_type=importance_type,
            scoring=scoring,
            n_iter=n_iter,
            n_repeats=n_repeats,
            quantile=quantile,
            shadow_quantile=shadow_quantile,
            include_tentative=include_tentative,
            step=step,
            early_stopping_rounds=early_stopping_rounds,
            rfe_tolerance=rfe_tolerance,
            fdr=fdr,
            knockoff_solver=knockoff_solver,
            knockoff_offset=knockoff_offset,
            cpi_conditional_model=cpi_conditional_model,
            nan_strategy=nan_strategy,
            alpha=alpha,
            p_adjust=p_adjust,
            threshold=threshold,
            val_fraction=val_fraction,
            min_features_to_select=min_features_to_select,
            max_features=max_features,
            enable_categorical=enable_categorical,
            feature_types=feature_types,
            preserve_dataframe=preserve_dataframe,
            n_jobs=n_jobs,
            random_state=random_state,
        )
