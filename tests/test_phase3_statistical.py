"""Phase 3 tests: Boruta-SHAP, in-house Knockoffs, and in-house CPI."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pytest
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from skselect import FeatureSelector, LGBMFeatureSelector, XGBFeatureSelector
from skselect._methods_stat import (
    _generate_gaussian_knockoffs,
    _knockoff_threshold,
)


@pytest.mark.parametrize("solver", ["mvr", "sdp", "equi"])
def test_inhouse_gaussian_knockoff_exchangeability(solver: str) -> None:
    rng = np.random.default_rng(7)
    n_samples, n_features = 2500, 12
    # Toeplitz correlated Gaussian design matrix.
    idx = np.arange(n_features)
    true_cov = 0.7 ** np.abs(idx[:, None] - idx[None, :])
    X = rng.multivariate_normal(np.zeros(n_features), true_cov, size=n_samples)

    X_tilde, corr, diag_s = _generate_gaussian_knockoffs(
        X, solver=solver, rng=np.random.default_rng(99)
    )
    assert X_tilde.shape == X.shape
    assert np.all(diag_s > 0.0)
    assert float(np.min(np.linalg.eigvalsh(2.0 * corr - np.diag(diag_s)))) > 0.0

    z = (X - X.mean(axis=0)) / X.std(axis=0)
    zt = (X_tilde - X_tilde.mean(axis=0)) / X_tilde.std(axis=0)
    cov_zz = (z.T @ z) / n_samples
    cov_tt = (zt.T @ zt) / n_samples
    cov_zt = (z.T @ zt) / n_samples
    target_zt = corr - np.diag(diag_s)

    # Check second-order exchangeability axioms.
    rel_tt = np.linalg.norm(cov_tt - cov_zz, "fro") / np.linalg.norm(cov_zz, "fro")
    rel_zt = np.linalg.norm(cov_zt - target_zt, "fro") / np.linalg.norm(corr, "fro")
    assert rel_tt < 0.08
    assert rel_zt < 0.08


def test_knockoff_sample_is_invariant_to_eigenvector_signs(monkeypatch) -> None:
    X = np.random.default_rng(123).standard_normal((250, 12))
    X[:, 2] = X[:, 1] + 0.3 * X[:, 2]

    def sample() -> np.ndarray:
        return _generate_gaussian_knockoffs(X, rng=np.random.default_rng(55))[0]

    original = sample()
    eigh = np.linalg.eigh

    def signed_eigh(matrix):
        values, vectors = eigh(matrix)
        vectors[:, ::2] *= -1
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", signed_eigh)
    np.testing.assert_allclose(sample(), original, rtol=1e-12, atol=1e-12)


def test_knockoff_threshold_exact_math() -> None:
    W = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -0.5, -0.2])
    t_plus = _knockoff_threshold(W, fdr=0.1, offset=1)
    assert t_plus == pytest.approx(1.0)
    t_std = _knockoff_threshold(np.array([3.0, 2.0, -0.5]), fdr=0.1, offset=0)
    assert t_std == pytest.approx(2.0)
    assert np.isinf(_knockoff_threshold(np.array([1.0, -2.0, -3.0]), fdr=0.1, offset=1))


def test_knockoffs_global_null_and_signal_multi_backend() -> None:
    rng = np.random.default_rng(123)
    X_null = rng.standard_normal((400, 20))
    y_null = rng.standard_normal(400)
    sel_null = XGBFeatureSelector(
        method="knockoffs", fdr=0.1, knockoff_offset=1, random_state=123
    ).fit(X_null, y_null)
    assert int(sel_null.support_.sum()) == 0

    X = rng.standard_normal((800, 24))
    y = sum(
        (2.5 if i % 2 == 0 else -2.5) * X[:, i] for i in range(10)
    ) + 0.4 * rng.standard_normal(800)
    sel_xgb = XGBFeatureSelector(
        method="knockoffs",
        fdr=0.2,
        knockoff_offset=0,
        knockoff_solver="mvr",
        random_state=5,
    ).fit(X, y)
    assert float(sel_xgb.support_[:10].mean()) >= 0.7
    # An FDR target is not a deterministic cap on false positives for one draw.
    # Verify the first admissible threshold on this particular realization.
    w = sel_xgb.knockoff_w_
    eligible = [
        t
        for t in np.unique(np.abs(w))
        if t > 0 and np.count_nonzero(w <= -t) <= 0.2 * max(1, np.count_nonzero(w >= t))
    ]
    np.testing.assert_array_equal(sel_xgb.raw_support_, w >= min(eligible))

    sel_lgb = LGBMFeatureSelector(
        method="knockoffs",
        fdr=0.2,
        knockoff_offset=0,
        random_state=5,
    ).fit(X, y)
    assert float(sel_lgb.support_[:10].mean()) >= 0.7

    sel_ridge = FeatureSelector(
        estimator=Ridge(alpha=1.0),
        method="knockoffs",
        fdr=0.2,
        knockoff_offset=0,
        random_state=5,
    ).fit(X, y)
    assert float(sel_ridge.support_[:10].mean()) >= 0.8


def test_knockoff_error_criteria_over_independent_datasets() -> None:
    """Smoke-test both filters on 32 paired, independently generated problems."""
    q = 0.2
    errors = np.empty((32, 2))
    power = np.empty((32, 2))
    plus_false_counts = []
    for seed in range(32):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((800, 24))
        y = X[:, :10] @ np.tile([2.5, -2.5], 5) + 0.4 * rng.standard_normal(800)
        sel = XGBFeatureSelector(method="knockoffs", fdr=q, random_state=seed).fit(X, y)
        w = sel.knockoff_w_
        for offset in (0, 1):
            chosen = w >= _knockoff_threshold(w, fdr=q, offset=offset)
            false_count = int(chosen[10:].sum())
            size = int(chosen.sum())
            power[seed, offset] = chosen[:10].mean()
            if offset:
                np.testing.assert_array_equal(chosen, sel.raw_support_)
                plus_false_counts.append(false_count)
                errors[seed, offset] = false_count / max(1, size)
            else:
                errors[seed, offset] = false_count / (size + 1.0 / q)
    # Allow for Monte Carlo variation in each diagnostic. This is a regression
    # check for this generator, not a distribution-free statistical guarantee.
    mcse = errors.std(axis=0, ddof=1) / np.sqrt(len(errors))
    assert np.all(errors.mean(axis=0) <= q + 2 * mcse)
    assert np.all(power.mean(axis=0) >= 0.7)
    assert np.mean(plus_false_counts) <= 3


def test_boruta_shap_statuses_multi_backend() -> None:
    rng = np.random.default_rng(21)
    X = rng.standard_normal((450, 14))
    X[:, 2] = 0.88 * X[:, 0] + np.sqrt(1.0 - 0.88**2) * rng.standard_normal(450)
    y = 2.8 * X[:, 0] + 2.5 * np.sin(X[:, 1]) + 0.3 * rng.standard_normal(450)

    for sel in [
        XGBFeatureSelector(
            estimator=xgb.XGBRegressor(n_estimators=50, max_depth=3, verbosity=0),
            method="boruta_shap",
            n_iter=20,
            random_state=7,
        ),
        LGBMFeatureSelector(
            estimator=lgb.LGBMRegressor(n_estimators=50, num_leaves=7, verbose=-1),
            method="boruta_shap",
            n_iter=20,
            random_state=7,
        ),
        FeatureSelector(
            estimator=RandomForestRegressor(n_estimators=40, max_depth=5),
            method="boruta_shap",
            n_iter=16,
            random_state=7,
        ),
    ]:
        sel.fit(X, y)
        assert sel.boruta_status_ is not None
        assert set(sel.boruta_status_.tolist()).issubset(
            {"Accepted", "Rejected", "Tentative"}
        )
        assert sel.boruta_status_[0] == "Accepted"
        assert sel.boruta_status_[1] == "Accepted"
        assert int(sel.support_[3:].sum()) <= 1


@pytest.mark.parametrize("cond_model", ["ridge", "xgb", "lgbm"])
def test_cpi_rejects_strong_collinear_proxy(cond_model: str) -> None:
    rng = np.random.default_rng(31)
    n_tr, n_val, n_feat = 900, 500, 12
    rho = 0.92
    X_tr = rng.standard_normal((n_tr, n_feat))
    X_val = rng.standard_normal((n_val, n_feat))
    X_tr[:, 2] = rho * X_tr[:, 0] + np.sqrt(1.0 - rho**2) * rng.standard_normal(n_tr)
    X_val[:, 2] = rho * X_val[:, 0] + np.sqrt(1.0 - rho**2) * rng.standard_normal(n_val)
    y_tr = 3.0 * X_tr[:, 0] + 2.2 * np.sin(X_tr[:, 1]) + 0.3 * rng.standard_normal(n_tr)
    y_val = (
        3.0 * X_val[:, 0] + 2.2 * np.sin(X_val[:, 1]) + 0.3 * rng.standard_normal(n_val)
    )

    sel = XGBFeatureSelector(
        method="cpi",
        cpi_conditional_model=cond_model,
        n_repeats=8,
        fdr=0.1,
        random_state=31,
    ).fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    assert sel.support_[0]
    assert sel.support_[1]
    assert not sel.support_[2]
    assert int(sel.support_[3:].sum()) == 0
