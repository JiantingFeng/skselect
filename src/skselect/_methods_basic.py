"""Phase 2 basic and iterative feature selection methods."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import get_scorer
from sklearn.model_selection import train_test_split

from ._backends import (
    _extract_importance,
    _fit_backend_estimator,
    _get_best_iteration,
    _lock_fitted_single_thread,
    _predict_proba_safe,
    _predict_safe,
)
from ._parallel import _adjust_pvalues, _parallel_execute, _spawn_rngs


@dataclass
class _MethodResult:
    """Uniform output record returned by every selection method."""

    support: np.ndarray
    importances: np.ndarray
    importances_std: np.ndarray | None = None
    p_values: np.ndarray | None = None
    p_values_adj: np.ndarray | None = None
    ranking: np.ndarray | None = None
    fitted_estimator: Any | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def _is_metric(scoring: Any) -> bool:
    """Distinguish metrics with keyword-only options from estimator scorers."""
    if not callable(scoring):
        return False
    try:
        params = inspect.signature(scoring).parameters.values()
    except (TypeError, ValueError):
        return False
    return (
        sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params) == 2
    )


def _uses_proba(scoring: Any, is_classification: bool) -> bool:
    name = getattr(scoring, "__name__", "").lower()
    return is_classification and any(
        tok in name for tok in ("auc", "log_loss", "brier", "proba")
    )


def _auc_scores(estimator: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X))
    return _predict_proba_safe(estimator, X)[:, 1]


def _resolve_scorer(
    scoring: str | Callable[..., float] | None,
    is_classification: bool,
) -> Callable[[Any, np.ndarray, np.ndarray], float]:
    """Build a higher-is-better scorer ``(estimator, X, y) -> float``."""
    if scoring is None:
        return get_scorer(
            "neg_log_loss" if is_classification else "neg_root_mean_squared_error"
        )
    if isinstance(scoring, str):
        return get_scorer(scoring)
    if callable(scoring):
        if not _is_metric(scoring):
            return scoring
        wants_proba = _uses_proba(scoring, is_classification)

        def _wrapped(estimator: Any, X_eval: np.ndarray, y_eval: np.ndarray) -> float:
            if wants_proba:
                proba = estimator.predict_proba(X_eval)
                preds = proba[:, 1] if proba.shape[1] == 2 else proba
            else:
                preds = estimator.predict(X_eval)
            return float(scoring(y_eval, preds))

        return _wrapped
    raise TypeError(
        "`scoring` must be None, a scikit-learn scorer name, or a callable."
    )


def _score_quietly(
    scorer: Callable[[Any, np.ndarray, np.ndarray], float],
    estimator: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    """Evaluate scorer while suppressing benign LightGBM feature-name notices."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*feature names.*")
        return float(scorer(estimator, X_eval, y_eval))


def _split_train_val(
    X: np.ndarray,
    y: np.ndarray,
    is_classification: bool,
    val_fraction: float,
    random_state: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic internal train/validation split."""
    stratify: np.ndarray | None = None
    if is_classification:
        _, counts = np.unique(y, return_counts=True)
        if np.all(counts >= 2):
            stratify = y
    X_tr, X_val, y_tr, y_val = train_test_split(
        X,
        y,
        test_size=val_fraction,
        random_state=random_state,
        stratify=stratify,
    )
    if is_classification and np.unique(y_tr).size != np.unique(y).size:
        raise ValueError(
            "Some classes are absent from the training split. Provide a split "
            "with all classes in training, or set task='regression' for "
            "integer-valued regression targets."
        )
    return X_tr, X_val, y_tr, y_val


def _run_gain(
    X: np.ndarray,
    y: np.ndarray,
    base_estimator: Any,
    *,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    threshold: float | None = None,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Built-in gain importance baseline (also ideal as fast Stage 1)."""
    est = _fit_backend_estimator(
        base_estimator,
        X,
        y,
        feature_types=feature_types,
        enable_categorical=enable_categorical,
        fit_params=fit_params,
    )
    imp = _extract_importance(
        est,
        X,
        "gain",
        feature_types=feature_types,
        enable_categorical=enable_categorical,
    )
    cutoff = float(np.mean(imp)) if threshold is None else float(threshold)
    support = (imp > cutoff) & (imp > 0.0)
    return _MethodResult(support=support, importances=imp, fitted_estimator=est)


def _permutation_sample_losses(
    scoring: str | Callable[..., float] | None,
    is_classification: bool,
    estimator: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
) -> np.ndarray | None:
    """Return per-sample validation losses for decomposable scorers."""
    if scoring is None:
        key = "neg_log_loss" if is_classification else "neg_root_mean_squared_error"
    elif isinstance(scoring, str):
        key = scoring
    else:
        return None

    if key == "neg_log_loss" and is_classification:
        proba = _predict_proba_safe(estimator, X_eval)
        idx = np.asarray(y_eval, dtype=np.int64)
        p_true = np.clip(proba[np.arange(len(idx)), idx], 1e-15, 1.0 - 1e-15)
        return -np.log(p_true)
    if key in ("neg_mean_squared_error", "neg_root_mean_squared_error") and (
        not is_classification
    ):
        preds = _predict_safe(estimator, X_eval).astype(np.float64)
        return (np.asarray(y_eval, dtype=np.float64) - preds) ** 2
    return None


def _run_permutation(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    base_estimator: Any,
    is_classification: bool,
    *,
    scoring: str | Callable[..., float] | None = None,
    n_repeats: int = 10,
    alpha: float = 0.05,
    p_adjust: str = "bh",
    threshold: float | None = None,
    n_jobs: int = -1,
    random_state: int | None = None,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Validation permutation importance with sample-aware significance tests.

    Reports repeat mean and repeat standard deviation in ``importances_`` and
    ``importances_std_``. Computes p-values against validation sampling
    variance (paired per-sample t-test for decomposable losses, paired
    bootstrap for general 2-arg callables and ranking scorers like ROC-AUC),
    falling back to repeat-level t-tests only for opaque 3-arg scorers.
    """
    if X_val is None or y_val is None:
        raise ValueError(
            "method='permutation' requires explicit `X_val` and `y_val` "
            "passed to `fit(X, y, X_val=..., y_val=...)`."
        )
    if X_val.shape[1] != X.shape[1]:
        raise ValueError(
            f"`X_val` feature count ({X_val.shape[1]}) must match `X` ({X.shape[1]})."
        )
    if X_val.shape[0] != y_val.shape[0]:
        raise ValueError(
            f"`X_val` row count ({X_val.shape[0]}) must match `y_val` "
            f"({y_val.shape[0]})."
        )
    if n_repeats < 1:
        raise ValueError("`n_repeats` must be >= 1.")

    est = _fit_backend_estimator(
        base_estimator,
        X,
        y,
        feature_types=feature_types,
        enable_categorical=enable_categorical,
        eval_set=(X_val, y_val),
        fit_params=fit_params,
    )
    _lock_fitted_single_thread(est)

    scorer = _resolve_scorer(scoring, is_classification)
    base_score = _score_quietly(scorer, est, X_val, y_val)
    base_sample_losses = _permutation_sample_losses(
        scoring, is_classification, est, X_val, y_val
    )
    use_bootstrap = (
        base_sample_losses is None
        and X_val.shape[0] >= 10
        and (scoring == "roc_auc" or _is_metric(scoring))
    )
    base_preds: np.ndarray | None = None
    boot_metric: Callable[[np.ndarray, np.ndarray], float] | None = None
    n_boot = 120
    if use_bootstrap:
        if scoring == "roc_auc":
            from sklearn.metrics import roc_auc_score

            boot_metric = lambda yt, yp: float(roc_auc_score(yt, yp))  # noqa: E731
            base_preds = _auc_scores(est, X_val)
        elif scoring is not None and not isinstance(scoring, str):
            boot_metric = scoring
            if _uses_proba(scoring, is_classification):
                proba = _predict_proba_safe(est, X_val)
                base_preds = proba[:, 1] if proba.shape[1] == 2 else proba
            else:
                base_preds = _predict_safe(est, X_val)

    n_val = X_val.shape[0]
    n_features = X.shape[1]
    rngs = _spawn_rngs(random_state, n_features)
    boot_idx: np.ndarray | None = None
    if use_bootstrap:
        b_rng = np.random.default_rng(
            None if random_state is None else random_state + 997
        )
        boot_idx = b_rng.integers(0, n_val, size=(n_boot, n_val))

    def _eval_feature(
        args: tuple[int, np.random.Generator],
    ) -> tuple[np.ndarray, float]:
        col_idx, rng = args
        x_buf = X_val.copy()
        orig_col = X_val[:, col_idx]
        deltas = np.empty(n_repeats, dtype=np.float64)
        sample_losses: list[np.ndarray] = []
        perm_preds_list: list[np.ndarray] = []

        for rep in range(n_repeats):
            x_buf[:, col_idx] = orig_col[rng.permutation(n_val)]
            deltas[rep] = base_score - _score_quietly(scorer, est, x_buf, y_val)
            if base_sample_losses is not None:
                sl = _permutation_sample_losses(
                    scoring, is_classification, est, x_buf, y_val
                )
                assert sl is not None
                sample_losses.append(sl)
            elif use_bootstrap and boot_metric is not None:
                if scoring == "roc_auc":
                    perm_preds_list.append(_auc_scores(est, x_buf))
                elif _uses_proba(scoring, is_classification):
                    pr = _predict_proba_safe(est, x_buf)
                    perm_preds_list.append(pr[:, 1] if pr.shape[1] == 2 else pr)
                else:
                    perm_preds_list.append(_predict_safe(est, x_buf))

        # Compute validation-variance-aware one-sided p-value.
        if base_sample_losses is not None and n_val > 1:
            diff_i = np.mean(sample_losses, axis=0) - base_sample_losses
            mean_d = float(np.mean(diff_i))
            std_d = float(np.std(diff_i, ddof=1))
            if mean_d > 0.0 and std_d > 0.0:
                p_val = float(stats.t.sf(mean_d / (std_d / np.sqrt(n_val)), n_val - 1))
            else:
                p_val = 1.0
        elif (
            use_bootstrap
            and boot_metric is not None
            and base_preds is not None
            and boot_idx is not None
        ):
            non_pos = valid = 0
            for b in range(n_boot):
                idx = boot_idx[b]
                yt_b = y_val[idx]
                if is_classification and np.unique(yt_b).size < 2:
                    continue
                pp_b = perm_preds_list[b % n_repeats][idx]
                d_b = float(boot_metric(yt_b, base_preds[idx])) - float(
                    boot_metric(yt_b, pp_b)
                )
                if not np.isfinite(d_b):
                    continue
                valid += 1
                if d_b <= 0.0:
                    non_pos += 1
            p_val = float((1 + non_pos) / (valid + 1))
        elif n_repeats > 1:
            m_d = float(np.mean(deltas))
            s_d = float(np.std(deltas, ddof=1))
            if m_d > 0.0 and s_d > 0.0:
                p_val = float(
                    stats.t.sf(m_d / (s_d / np.sqrt(float(n_repeats))), n_repeats - 1)
                )
            else:
                p_val = 1.0
        else:
            # A single opaque score supplies no variance estimate.
            p_val = 1.0
        return deltas, p_val

    results = _parallel_execute(
        _eval_feature, list(zip(range(n_features), rngs)), n_jobs=n_jobs
    )
    delta_mat = np.vstack([r[0] for r in results])
    p_values = np.array([r[1] for r in results], dtype=np.float64)
    imp_mean = delta_mat.mean(axis=1)
    imp_std = (
        delta_mat.std(axis=1, ddof=1)
        if n_repeats > 1
        else np.zeros(n_features, dtype=np.float64)
    )

    p_adj = _adjust_pvalues(p_values, method=p_adjust)
    cutoff = 0.0 if threshold is None else float(threshold)
    support = (imp_mean > cutoff) & (p_adj <= alpha)
    return _MethodResult(
        support=support,
        importances=imp_mean,
        importances_std=imp_std,
        p_values=p_values,
        p_values_adj=p_adj,
        fitted_estimator=est,
        extras={"base_score": base_score, "permutation_deltas": delta_mat},
    )


def _run_null_importance(
    X: np.ndarray,
    y: np.ndarray,
    base_estimator: Any,
    *,
    importance_type: str = "shap",
    n_iter: int = 50,
    quantile: float = 0.95,
    n_jobs: int = -1,
    random_state: int | None = None,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Compare actual importance against target-permuted null distributions."""
    if n_iter < 1:
        raise ValueError("`n_iter` must be >= 1.")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("`quantile` must be in (0, 1].")

    actual_est = _fit_backend_estimator(
        base_estimator,
        X,
        y,
        feature_types=feature_types,
        enable_categorical=enable_categorical,
        fit_params=fit_params,
    )
    actual_imp = _extract_importance(
        actual_est,
        X,
        importance_type,
        feature_types=feature_types,
        enable_categorical=enable_categorical,
    )
    rngs = _spawn_rngs(random_state, n_iter)

    def _null_round(rng: np.random.Generator) -> np.ndarray:
        y_perm = y[rng.permutation(y.shape[0])]
        est = _fit_backend_estimator(
            base_estimator,
            X,
            y_perm,
            feature_types=feature_types,
            enable_categorical=enable_categorical,
            single_thread=True,
            rng=rng,
            fit_params=fit_params,
        )
        return _extract_importance(
            est,
            X,
            importance_type,
            feature_types=feature_types,
            enable_categorical=enable_categorical,
        )

    null_dist = np.column_stack(_parallel_execute(_null_round, rngs, n_jobs=n_jobs))
    null_thresholds = np.quantile(null_dist, quantile, axis=1)
    null_std = np.std(null_dist, axis=1, ddof=1 if n_iter > 1 else 0)
    p_values = (1.0 + np.sum(null_dist >= actual_imp[:, None], axis=1)) / (
        float(n_iter) + 1.0
    )
    support = actual_imp > np.maximum(null_thresholds, 1e-12)
    return _MethodResult(
        support=support,
        importances=actual_imp,
        importances_std=null_std,
        p_values=p_values,
        p_values_adj=p_values.copy(),
        fitted_estimator=actual_est,
        extras={
            "null_thresholds": null_thresholds,
            "null_distributions": null_dist,
        },
    )


def _run_rfe(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    base_estimator: Any,
    is_classification: bool,
    *,
    importance_type: str = "shap",
    scoring: str | Callable[..., float] | None = None,
    step: int | float = 0.1,
    min_features_to_select: int = 1,
    early_stopping_rounds: int | None = None,
    val_fraction: float = 0.25,
    rfe_tolerance: float = 1e-4,
    random_state: int | None = None,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Iterative backward elimination choosing the best parsimonious subset."""
    if step <= 0:
        raise ValueError("`step` must be strictly positive.")

    if X_val is None or y_val is None:
        X_tr, X_ev, y_tr, y_ev = _split_train_val(
            X, y, is_classification, val_fraction, random_state
        )
    else:
        X_tr, X_ev, y_tr, y_ev = X, X_val, y, y_val

    scorer = _resolve_scorer(scoring, is_classification)
    n_features = X.shape[1]
    min_keep = max(1, min(min_features_to_select, n_features))
    active = np.arange(n_features, dtype=np.int64)
    elim_order = np.zeros(n_features, dtype=np.int64)
    history: list[dict[str, Any]] = []
    full_importances: np.ndarray | None = None
    models_by_size: dict[int, Any] = {}

    elim_round = 0
    while True:
        sub_ft = (
            [feature_types[int(i)] for i in active]
            if feature_types is not None
            else None
        )
        X_tr_sub = X_tr[:, active]
        X_ev_sub = X_ev[:, active]
        est = _fit_backend_estimator(
            base_estimator,
            X_tr_sub,
            y_tr,
            feature_types=sub_ft,
            enable_categorical=enable_categorical,
            eval_set=(X_ev_sub, y_ev),
            early_stopping_rounds=early_stopping_rounds,
            fit_params=fit_params,
        )
        val_score = _score_quietly(scorer, est, X_ev_sub, y_ev)
        step_imp = _extract_importance(
            est,
            X_ev_sub,
            importance_type,
            feature_types=sub_ft,
            enable_categorical=enable_categorical,
        )
        if full_importances is None:
            full_importances = step_imp.copy()
        history.append(
            {
                "n_features": int(active.size),
                "val_score": val_score,
                "support_indices": active.copy(),
                "best_iteration": _get_best_iteration(est),
            }
        )
        models_by_size[int(active.size)] = est

        if active.size <= min_keep:
            break

        if isinstance(step, float) and step < 1.0:
            raw_drop = max(1, int(round(step * active.size)))
        else:
            raw_drop = max(1, int(step))
        n_drop = min(raw_drop, active.size - min_keep)
        order = np.argsort(step_imp, kind="mergesort")
        dropped = active[order[:n_drop]]
        active = np.sort(active[order[n_drop:]])
        elim_round += 1
        elim_order[dropped] = elim_round

    max_score = max(entry["val_score"] for entry in history)
    candidates = [
        entry for entry in history if entry["val_score"] >= max_score - rfe_tolerance
    ]
    best_entry = min(candidates, key=lambda entry: entry["n_features"])
    support = np.zeros(n_features, dtype=bool)
    support[best_entry["support_indices"]] = True

    final_ranking = np.ones(n_features, dtype=np.int64)
    if elim_round > 0:
        max_elim = int(np.max(elim_order))
        for idx in range(n_features):
            if support[idx]:
                final_ranking[idx] = 1
            elif elim_order[idx] > 0:
                final_ranking[idx] = max_elim - elim_order[idx] + 2
            else:
                final_ranking[idx] = 2

    assert full_importances is not None
    return _MethodResult(
        support=support,
        importances=full_importances,
        ranking=final_ranking,
        fitted_estimator=models_by_size[int(best_entry["n_features"])],
        extras={
            "rfe_history": history,
            "best_n_features": int(best_entry["n_features"]),
            "best_val_score": float(best_entry["val_score"]),
        },
    )
