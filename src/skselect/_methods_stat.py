"""Phase 3 in-house statistical feature selection methods.

Implements Boruta-SHAP, second-order Gaussian knockoffs (adaptive correlation
thresholding, Sherman-Morrison MVR/SDP updates and the Barber-Candes
Knockoff/Knockoff+ filter), and conditional permutation importance (in-house
SVD-GCV Ridge and shallow tree conditional models) with zero external
feature-selection dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats
from sklearn.base import clone

from ._adapters import _impute_array
from ._backends import (
    _build_shallow_conditional_model,
    _detect_backend,
    _extract_importance,
    _fit_backend_estimator,
    _lock_fitted_single_thread,
    _predict_proba_safe,
    _predict_safe,
)
from ._methods_basic import _MethodResult, _split_train_val
from ._parallel import _adjust_pvalues, _parallel_execute, _spawn_rngs


def _run_boruta_shap(
    X: np.ndarray,
    y: np.ndarray,
    base_estimator: Any,
    *,
    importance_type: str = "shap",
    n_iter: int = 50,
    shadow_quantile: float = 1.0,
    alpha: float = 0.05,
    p_adjust: str = "bonferroni",
    include_tentative: bool = False,
    n_jobs: int = -1,
    random_state: int | None = None,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Shadow-feature importance testing with exact binomial hypothesis tests."""
    if n_iter < 1:
        raise ValueError("`n_iter` must be >= 1.")
    if not 0.0 < shadow_quantile <= 1.0:
        raise ValueError("`shadow_quantile` must be in (0, 1].")

    n_rows, n_features = X.shape
    aug_ft: list[str] | None = (
        list(feature_types) + list(feature_types) if feature_types is not None else None
    )
    rngs = _spawn_rngs(random_state, n_iter)

    def _shadow_trial(
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        x_shadow = np.empty_like(X)
        for j in range(n_features):
            x_shadow[:, j] = X[rng.permutation(n_rows), j]
        x_aug = np.hstack([X, x_shadow])
        # Randomly shuffle all 2P columns to remove tree index tie-breaking bias.
        perm = rng.permutation(2 * n_features)
        perm_ft = [aug_ft[int(k)] for k in perm] if aug_ft is not None else None
        est = _fit_backend_estimator(
            base_estimator,
            x_aug[:, perm],
            y,
            feature_types=perm_ft,
            enable_categorical=enable_categorical,
            single_thread=True,
            rng=rng,
            fit_params=fit_params,
        )
        imp_perm = _extract_importance(
            est,
            x_aug[:, perm],
            importance_type,
            feature_types=perm_ft,
            enable_categorical=enable_categorical,
        )
        imp_full = np.empty(2 * n_features, dtype=np.float64)
        imp_full[perm] = imp_perm
        imp_orig = imp_full[:n_features]
        imp_shadow = imp_full[n_features:]
        tau = float(np.quantile(imp_shadow, shadow_quantile))
        hits = imp_orig > max(tau, 1e-12)
        return hits, imp_orig, tau

    trials = _parallel_execute(_shadow_trial, rngs, n_jobs=n_jobs)
    hits_mat = np.vstack([t[0] for t in trials])
    orig_mat = np.vstack([t[1] for t in trials])
    taus = np.array([t[2] for t in trials], dtype=np.float64)

    hits = hits_mat.sum(axis=0).astype(np.int64)
    p_greater = np.array(
        [
            float(
                stats.binomtest(int(h), n=n_iter, p=0.5, alternative="greater").pvalue
            )
            for h in hits
        ],
        dtype=np.float64,
    )
    p_less = np.array(
        [
            float(stats.binomtest(int(h), n=n_iter, p=0.5, alternative="less").pvalue)
            for h in hits
        ],
        dtype=np.float64,
    )
    p_greater_adj = _adjust_pvalues(p_greater, method=p_adjust)
    p_less_adj = _adjust_pvalues(p_less, method=p_adjust)

    status = np.full(n_features, "Tentative", dtype=object)
    status[p_greater_adj <= alpha] = "Accepted"
    status[(status != "Accepted") & (p_less_adj <= alpha)] = "Rejected"

    support = status == "Accepted"
    if include_tentative:
        support = support | (status == "Tentative")

    return _MethodResult(
        support=support,
        importances=orig_mat.mean(axis=0),
        importances_std=orig_mat.std(axis=0, ddof=1 if n_iter > 1 else 0),
        p_values=p_greater,
        p_values_adj=p_greater_adj,
        extras={
            "boruta_status": status,
            "boruta_hits": hits,
            "boruta_p_less": p_less_adj,
            "shadow_thresholds": taus,
        },
    )


def _adaptive_threshold_corr(Z: np.ndarray, min_eig: float = 1e-3) -> np.ndarray:
    """Adaptive Lasso generalized correlation thresholding (pure NumPy).

    Implements Rothman, Levina & Zhu (2009) with ``gamma = 2`` and threshold
    ``tau = 2 / sqrt(N)``. Unlike global scalar Ledoit-Wolf shrinkage, this
    zeros spurious weak correlations between independent noise features while
    preserving strong true correlations (e.g., ``rho = 0.85..0.95``) needed for
    second-order knockoff exchangeability.
    """
    n_samples, n_features = Z.shape
    if n_features == 1:
        return np.array([[1.0]], dtype=np.float64)

    s_emp = (Z.T @ Z) / float(n_samples)
    s_emp = 0.5 * (s_emp + s_emp.T)
    tau = 2.0 / float(np.sqrt(float(n_samples)))
    abs_s = np.abs(s_emp)
    penalty = (tau**3) / np.maximum(abs_s * abs_s, 1e-12)
    sigma = np.sign(s_emp) * np.maximum(0.0, abs_s - penalty)
    sigma = 0.5 * (sigma + sigma.T)
    np.fill_diagonal(sigma, 1.0)

    eigvals, eigvecs = np.linalg.eigh(sigma)
    if float(np.min(eigvals)) < min_eig:
        eigvals = np.maximum(eigvals, min_eig)
        sigma = (eigvecs * eigvals) @ eigvecs.T
        sigma = 0.5 * (sigma + sigma.T)
        inv_std = 1.0 / np.sqrt(np.maximum(np.diag(sigma), 1e-12))
        sigma = sigma * np.outer(inv_std, inv_std)
        np.fill_diagonal(sigma, 1.0)
    return sigma


def _solve_knockoff_diag_s(
    sigma: np.ndarray,
    solver: str = "mvr",
    max_iter: int = 25,
) -> np.ndarray:
    """Compute diagonal matrix S = diag(s) with 2*Sigma - S >> 0 (pure NumPy)."""
    if solver not in ("mvr", "sdp", "equi"):
        raise ValueError(
            f"`knockoff_solver` must be 'mvr', 'sdp', or 'equi'; got {solver!r}."
        )
    n_features = sigma.shape[0]
    eigmin = float(np.min(np.linalg.eigvalsh(sigma)))
    s_eq = min(0.99, max(1e-4, 1.8 * eigmin))
    s = np.full(n_features, s_eq, dtype=np.float64)
    if solver == "equi" or n_features == 1:
        if n_features == 1:
            s[0] = 1.0
        return s

    m_mat = 2.0 * sigma - np.diag(s)
    for _ in range(10):
        if float(np.min(np.linalg.eigvalsh(m_mat))) > 1e-6:
            break
        s *= 0.85
        m_mat = 2.0 * sigma - np.diag(s)
    m_inv = np.linalg.inv(m_mat)

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(n_features):
            d_j = float(m_inv[j, j])
            if d_j <= 1e-12:
                continue
            col_j = m_inv[:, j]
            lo = -s[j] + 1e-6
            hi = min(1.0 - s[j], (1.0 - 1e-4) / d_j)
            if hi < lo:
                continue
            if solver == "mvr":
                c_sqrt = float(np.sqrt(max(np.dot(col_j, col_j), 1e-15)))
                delta = (1.0 - s[j] * c_sqrt) / (c_sqrt + d_j)
            else:
                # Damped SDP coordinate step avoids starving correlated neighbors.
                delta = 0.5 * hi
            delta = float(np.clip(delta, lo, hi))
            if abs(delta) < 1e-7:
                continue
            denom = 1.0 - delta * d_j
            if denom <= 1e-6:
                continue
            s[j] += delta
            m_inv += (delta / denom) * np.outer(col_j, col_j)
            max_delta = max(max_delta, abs(delta))
        m_inv = 0.5 * (m_inv + m_inv.T)
        if max_delta < 1e-5:
            break

    # Final safety projection in case floating-point updates drifted near boundary.
    while float(np.min(np.linalg.eigvalsh(2.0 * sigma - np.diag(s)))) <= 1e-7:
        s *= 0.95
    return s


def _generate_gaussian_knockoffs(
    X: np.ndarray,
    *,
    solver: str = "mvr",
    is_categorical: np.ndarray | None = None,
    n_categories: dict[int, int] | None = None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate in-house second-order Gaussian knockoffs matching moments of X."""
    n_samples, n_features = X.shape
    mu = np.mean(X, axis=0)
    sigma_vec = np.std(X, axis=0, ddof=1 if n_samples > 1 else 0)
    active = sigma_vec > 1e-12
    x_tilde = X.copy()
    if not np.any(active):
        return x_tilde, np.eye(n_features), np.zeros(n_features)

    act_idx = np.flatnonzero(active)
    z_act = (X[:, act_idx] - mu[act_idx]) / sigma_vec[act_idx]
    corr = _adaptive_threshold_corr(z_act)
    s_act = _solve_knockoff_diag_s(corr, solver=solver)

    corr_inv = np.linalg.inv(corr)
    s_mat = np.diag(s_act)
    a_mat = np.eye(act_idx.size) - corr_inv @ s_mat
    c_cond = 2.0 * s_mat - s_mat @ corr_inv @ s_mat
    c_cond = 0.5 * (c_cond + c_cond.T)
    eigvals, eigvecs = np.linalg.eigh(c_cond)
    # A bare Q sqrt(D) factor changes the seeded sample if a different LAPACK
    # implementation flips eigenvectors or rotates a repeated eigenspace.
    # The symmetric PSD square root Q sqrt(D) Q.T is invariant to both.
    l_mat = (eigvecs * np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T

    noise = rng.standard_normal(z_act.shape)
    z_tilde = z_act @ a_mat + noise @ l_mat.T
    x_tilde[:, act_idx] = z_tilde * sigma_vec[act_idx] + mu[act_idx]

    if is_categorical is not None:
        cat_indices = np.flatnonzero(is_categorical)
        for j in cat_indices:
            max_code = (
                max(0, n_categories[int(j)] - 1)
                if n_categories is not None and int(j) in n_categories
                else int(np.max(X[:, j]))
            )
            x_tilde[:, j] = np.clip(np.rint(x_tilde[:, j]), 0.0, float(max_code))

    s_full = np.zeros(n_features, dtype=np.float64)
    s_full[act_idx] = s_act
    return x_tilde, corr, s_full


def _knockoff_threshold(
    W: np.ndarray,
    *,
    fdr: float = 0.1,
    offset: int = 1,
) -> float:
    """Compute Barber-Candes Knockoff (offset=0) or Knockoff+ (offset=1) threshold."""
    if not 0.0 < fdr <= 1.0:
        raise ValueError("`fdr` must be in (0, 1].")
    if offset not in (0, 1):
        raise ValueError("`knockoff_offset` must be 0 or 1.")
    abs_w = np.abs(W)
    candidates = np.sort(np.unique(abs_w[abs_w > 0.0]))
    for t in candidates:
        num = float(offset) + float(np.sum(W <= -t))
        den = max(1.0, float(np.sum(W >= t)))
        if num / den <= fdr:
            return float(t)
    return float(np.inf)


def _run_knockoffs(
    X: np.ndarray,
    y: np.ndarray,
    base_estimator: Any,
    *,
    importance_type: str = "shap",
    fdr: float = 0.1,
    knockoff_solver: str = "mvr",
    knockoff_offset: int = 1,
    random_state: int | None = None,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    is_categorical: np.ndarray | None = None,
    n_categories: dict[int, int] | None = None,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Approximate Model-X knockoffs using a fitted Gaussian distribution."""
    # Domain-separate knockoff RNG from caller data-generation seeds.
    seed_seq = (
        np.random.SeedSequence()
        if random_state is None
        else np.random.SeedSequence([int(random_state), 0x4B4E4F43])
    )
    rng = np.random.default_rng(seed_seq)
    n_features = X.shape[1]

    if np.isnan(X).any():
        x_work = np.asarray(
            _impute_array(X, is_categorical=is_categorical), dtype=np.float64
        )
    else:
        x_work = X

    x_tilde, corr, diag_s = _generate_gaussian_knockoffs(
        x_work,
        solver=knockoff_solver,
        is_categorical=is_categorical,
        n_categories=n_categories,
        rng=rng,
    )
    x_concat = np.hstack([x_work, x_tilde])
    aug_ft: list[str] | None = (
        list(feature_types) + list(feature_types) if feature_types is not None else None
    )

    # Randomize column positions to mitigate tie-breaking preferences.
    perm = rng.permutation(2 * n_features)
    perm_ft = [aug_ft[int(k)] for k in perm] if aug_ft is not None else None
    est = _fit_backend_estimator(
        base_estimator,
        x_concat[:, perm],
        y,
        feature_types=perm_ft,
        enable_categorical=enable_categorical,
        rng=rng,
        fit_params=fit_params,
    )
    scores_perm = _extract_importance(
        est,
        x_concat[:, perm],
        importance_type,
        feature_types=perm_ft,
        enable_categorical=enable_categorical,
    )
    scores_full = np.empty(2 * n_features, dtype=np.float64)
    scores_full[perm] = scores_perm
    s_orig = scores_full[:n_features]
    s_tilde = scores_full[n_features:]

    w_stats = np.abs(s_orig) - np.abs(s_tilde)
    cutoff = _knockoff_threshold(w_stats, fdr=fdr, offset=knockoff_offset)
    support = (
        (w_stats >= cutoff) if np.isfinite(cutoff) else np.zeros(n_features, dtype=bool)
    )
    return _MethodResult(
        support=support,
        importances=w_stats,
        fitted_estimator=est,
        extras={
            "knockoff_w": w_stats,
            "knockoff_threshold": cutoff,
            "knockoff_diag_s": diag_s,
            "knockoff_orig_scores": s_orig,
            "knockoff_tilde_scores": s_tilde,
            "knockoff_corr_shape": corr.shape,
        },
    )


def _fit_predict_ridge_gcv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    alphas: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Pure NumPy SVD-based Ridge regression with exact GCV alpha selection."""
    mu_y = float(np.mean(y_tr))
    if X_tr.shape[1] == 0 or X_tr.shape[0] <= 2:
        return np.full(X_val.shape[0], mu_y, dtype=np.float64), 0.0

    mu_x = np.mean(X_tr, axis=0)
    x_c = X_tr - mu_x
    y_c = y_tr - mu_y
    if float(np.linalg.norm(x_c)) <= 1e-12:
        return np.full(X_val.shape[0], mu_y, dtype=np.float64), 0.0

    u_mat, s_vals, vt_mat = np.linalg.svd(x_c, full_matrices=False)
    if s_vals.size == 0:
        return np.full(X_val.shape[0], mu_y, dtype=np.float64), 0.0

    alpha_grid = (
        np.logspace(-4, 3, 30, dtype=np.float64)
        if alphas is None
        else np.asarray(alphas, dtype=np.float64)
    )
    s2 = s_vals * s_vals
    ut_y = u_mat.T @ y_c
    y_norm2 = float(np.dot(y_c, y_c))
    n_obs = float(X_tr.shape[0])

    # Vectorized exact GCV score across all candidate alphas.
    filt = s2[:, None] / (s2[:, None] + alpha_grid[None, :])
    rss = np.maximum(
        0.0,
        y_norm2 - np.sum((2.0 * filt - filt * filt) * (ut_y[:, None] ** 2), axis=0),
    )
    df = np.sum(filt, axis=0)
    denom = np.maximum(n_obs - 1.0 - df, 1e-6)
    gcv = rss / (denom * denom)
    best_alpha = float(alpha_grid[int(np.argmin(gcv))])

    coef = vt_mat.T @ ((s_vals / (s2 + best_alpha)) * ut_y)
    preds = mu_y + (X_val - mu_x) @ coef
    return np.asarray(preds, dtype=np.float64), best_alpha


def _per_sample_loss(
    fitted_model: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    is_classification: bool,
) -> np.ndarray:
    """Compute per-sample cross-entropy (clf) or squared error (reg)."""
    if is_classification:
        proba = _predict_proba_safe(fitted_model, X_eval)
        idx = np.asarray(y_eval, dtype=np.int64)
        p_true = np.clip(proba[np.arange(len(idx)), idx], 1e-15, 1.0 - 1e-15)
        return -np.log(p_true)
    preds = _predict_safe(fitted_model, X_eval).astype(np.float64)
    return (np.asarray(y_eval, dtype=np.float64) - preds) ** 2


def _eval_cpi_categorical_feature(
    col_idx: int,
    X_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    main_model: Any,
    is_classification: bool,
    base_loss: np.ndarray,
    *,
    cond_backend: str,
    n_repeats: int,
    feature_types: Sequence[str] | None,
    enable_categorical: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Conditional resampling for categorical feature j via shallow classifier."""
    n_features = X_tr.shape[1]
    other_cols = [i for i in range(n_features) if i != col_idx]
    other_ft = (
        [feature_types[i] for i in other_cols] if feature_types is not None else None
    )
    obs_tr = ~np.isnan(X_tr[:, col_idx])
    obs_val = ~np.isnan(X_val[:, col_idx])
    n_val = X_val.shape[0]
    if np.sum(obs_tr) < 5 or np.sum(obs_val) == 0:
        return np.zeros(n_val, dtype=np.float64)

    raw_classes, y_cond_tr = np.unique(X_tr[obs_tr, col_idx], return_inverse=True)
    if raw_classes.size <= 1:
        return np.zeros(n_val, dtype=np.float64)

    cond_base = _build_shallow_conditional_model(
        cond_backend,
        is_classification=True,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    cond_model = _fit_backend_estimator(
        cond_base,
        X_tr[obs_tr][:, other_cols],
        y_cond_tr,
        feature_types=other_ft,
        enable_categorical=enable_categorical,
        single_thread=True,
    )
    proba = _predict_proba_safe(cond_model, X_val[obs_val][:, other_cols])
    proba = np.maximum(proba, 0.0)
    row_sums = proba.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    uniform = 1.0 / raw_classes.size
    proba = np.where(row_sums > 0.0, proba / safe_sums, uniform)
    cdf = np.cumsum(proba, axis=1)
    cdf[:, -1] = 1.0

    obs_rows = np.flatnonzero(obs_val)
    perm_losses = np.empty((n_repeats, n_val), dtype=np.float64)
    for rep in range(n_repeats):
        u_draw = rng.random(obs_rows.size)[:, None]
        sampled_idx = np.argmax(cdf >= u_draw, axis=1)
        x_mod = X_val.copy()
        x_mod[obs_rows, col_idx] = raw_classes[sampled_idx]
        perm_losses[rep] = _per_sample_loss(main_model, x_mod, y_val, is_classification)
    return perm_losses.mean(axis=0) - base_loss


def _eval_cpi_continuous_feature(
    col_idx: int,
    X_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    main_model: Any,
    is_classification: bool,
    base_loss: np.ndarray,
    *,
    cond_choice: str | Any,
    cond_backend: str,
    nan_strategy: str,
    n_repeats: int,
    feature_types: Sequence[str] | None,
    is_categorical: np.ndarray,
    enable_categorical: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Conditional residual permutation for quantitative feature j."""
    n_features = X_tr.shape[1]
    other_cols = [i for i in range(n_features) if i != col_idx]
    other_ft = (
        [feature_types[i] for i in other_cols] if feature_types is not None else None
    )
    other_cat = is_categorical[other_cols]
    obs_tr = ~np.isnan(X_tr[:, col_idx])
    obs_val = ~np.isnan(X_val[:, col_idx])
    n_val = X_val.shape[0]
    if np.sum(obs_tr) < 5 or np.sum(obs_val) == 0:
        return np.zeros(n_val, dtype=np.float64)

    x_tr_m = X_tr[obs_tr][:, other_cols]
    y_tr_j = X_tr[obs_tr, col_idx]
    x_val_m = X_val[obs_val][:, other_cols]
    y_val_j = X_val[obs_val, col_idx]

    has_nan_other = bool(np.isnan(x_tr_m).any() or np.isnan(x_val_m).any())
    has_cat_other = bool(np.any(other_cat))

    if isinstance(cond_choice, str):
        if cond_choice == "auto":
            if not has_nan_other and not has_cat_other:
                mode = "ridge"
            elif nan_strategy == "impute":
                mode = "ridge"
            else:
                mode = "tree"
        else:
            mode = cond_choice

        if mode == "ridge":
            if has_nan_other:
                x_tr_fit, x_val_fit = _impute_array(
                    x_tr_m, x_val_m, is_categorical=other_cat
                )
            else:
                x_tr_fit, x_val_fit = x_tr_m, x_val_m
            x_hat_val, _ = _fit_predict_ridge_gcv(x_tr_fit, y_tr_j, x_val_fit)
        elif mode in ("tree", "xgb", "lgbm", "sklearn"):
            mode_map = {
                "tree": cond_backend,
                "xgb": "xgboost",
                "lgbm": "lightgbm",
                "sklearn": "sklearn",
            }
            tree_backend = mode_map[mode]
            cond_base = _build_shallow_conditional_model(
                tree_backend,
                is_classification=False,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            cond_model = _fit_backend_estimator(
                cond_base,
                x_tr_m,
                y_tr_j,
                feature_types=other_ft,
                enable_categorical=enable_categorical,
                single_thread=True,
            )
            x_hat_val = _predict_safe(cond_model, x_val_m).astype(np.float64)
        else:
            raise ValueError(
                f"Unknown `cpi_conditional_model`={cond_choice!r}. Expected 'auto', "
                "'ridge', 'tree', 'xgb', 'lgbm', 'sklearn', or an estimator instance."
            )
    else:
        cond_est = clone(cond_choice)
        cond_model = _fit_backend_estimator(
            cond_est,
            x_tr_m,
            y_tr_j,
            feature_types=other_ft,
            enable_categorical=enable_categorical,
            single_thread=True,
            rng=rng,
        )
        x_hat_val = _predict_safe(cond_model, x_val_m).astype(np.float64)

    residuals = y_val_j - x_hat_val
    obs_rows = np.flatnonzero(obs_val)
    perm_losses = np.empty((n_repeats, n_val), dtype=np.float64)
    for rep in range(n_repeats):
        eps_perm = residuals[rng.permutation(residuals.size)]
        x_mod = X_val.copy()
        x_mod[obs_rows, col_idx] = x_hat_val + eps_perm
        perm_losses[rep] = _per_sample_loss(main_model, x_mod, y_val, is_classification)
    return perm_losses.mean(axis=0) - base_loss


def _run_cpi(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    base_estimator: Any,
    is_classification: bool,
    *,
    cpi_conditional_model: str | Any = "auto",
    nan_strategy: str = "auto",
    n_repeats: int = 10,
    fdr: float = 0.1,
    alpha: float = 0.05,
    p_adjust: str = "bh",
    threshold: float | None = None,
    val_fraction: float = 0.25,
    n_jobs: int = -1,
    random_state: int | None = None,
    feature_types: Sequence[str] | None = None,
    is_categorical: np.ndarray | None = None,
    enable_categorical: bool = True,
    fit_params: dict[str, Any] | None = None,
) -> _MethodResult:
    """Conditional permutation importance with approximate paired t-tests."""
    if n_repeats < 1:
        raise ValueError("`n_repeats` must be >= 1.")
    if nan_strategy not in ("auto", "tree_fallback", "impute"):
        raise ValueError(
            "`nan_strategy` must be 'auto', 'tree_fallback', or 'impute'; "
            f"got {nan_strategy!r}."
        )

    if X_val is None or y_val is None:
        X_tr, X_ev, y_tr, y_ev = _split_train_val(
            X, y, is_classification, val_fraction, random_state
        )
    else:
        X_tr, X_ev, y_tr, y_ev = X, X_val, y, y_val

    n_features = X_tr.shape[1]
    cat_mask = (
        np.zeros(n_features, dtype=bool)
        if is_categorical is None
        else np.asarray(is_categorical, dtype=bool)
    )
    main_model = _fit_backend_estimator(
        base_estimator,
        X_tr,
        y_tr,
        eval_set=(X_ev, y_ev),
        feature_types=feature_types,
        enable_categorical=enable_categorical,
        fit_params=fit_params,
    )
    _lock_fitted_single_thread(main_model)
    base_loss = _per_sample_loss(main_model, X_ev, y_ev, is_classification)

    target_model = getattr(main_model, "estimator_", main_model)
    backend = _detect_backend(target_model)
    cond_backend = backend if backend in ("xgboost", "lightgbm") else "sklearn"
    rngs = _spawn_rngs(random_state, n_features)

    def _eval_col(args: tuple[int, np.random.Generator]) -> np.ndarray:
        col_idx, rng = args
        if cat_mask[col_idx]:
            return _eval_cpi_categorical_feature(
                col_idx,
                X_tr,
                X_ev,
                y_ev,
                main_model,
                is_classification,
                base_loss,
                cond_backend=cond_backend,
                n_repeats=n_repeats,
                feature_types=feature_types,
                enable_categorical=enable_categorical,
                rng=rng,
            )
        return _eval_cpi_continuous_feature(
            col_idx,
            X_tr,
            X_ev,
            y_ev,
            main_model,
            is_classification,
            base_loss,
            cond_choice=cpi_conditional_model,
            cond_backend=cond_backend,
            nan_strategy=nan_strategy,
            n_repeats=n_repeats,
            feature_types=feature_types,
            is_categorical=cat_mask,
            enable_categorical=enable_categorical,
            rng=rng,
        )

    delta_list = _parallel_execute(
        _eval_col, list(zip(range(n_features), rngs)), n_jobs=n_jobs
    )
    delta_mat = np.vstack(delta_list)
    n_val = X_ev.shape[0]
    imp_mean = delta_mat.mean(axis=1)
    imp_std = (
        delta_mat.std(axis=1, ddof=1)
        if n_val > 1
        else np.zeros(n_features, dtype=np.float64)
    )

    p_values = np.ones(n_features, dtype=np.float64)
    if n_val > 1:
        se = imp_std / np.sqrt(float(n_val))
        pos = (imp_mean > 0.0) & (se > 0.0)
        if np.any(pos):
            p_values[pos] = stats.t.sf(imp_mean[pos] / se[pos], df=n_val - 1)

    p_adj = _adjust_pvalues(p_values, method=p_adjust)
    sig_level = fdr if p_adjust == "bh" else alpha
    cutoff = 0.0 if threshold is None else float(threshold)
    support = (imp_mean > cutoff) & (p_adj <= sig_level)
    return _MethodResult(
        support=support,
        importances=imp_mean,
        importances_std=imp_std,
        p_values=p_values,
        p_values_adj=p_adj,
        fitted_estimator=main_model,
        extras={
            "base_loss_mean": float(np.mean(base_loss)),
            "cpi_sample_deltas": delta_mat,
        },
    )
