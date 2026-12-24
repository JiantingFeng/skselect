"""Phase 2 tests: permutation, null_importance, and RFE across backends."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pytest
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

from skselect import FeatureSelector, LGBMFeatureSelector, XGBFeatureSelector


def _simple_regression_data(
    seed: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((500, 15))
    X_val = rng.standard_normal((250, 15))
    y_tr = (
        3.0 * X_tr[:, 0]
        - 2.5 * X_tr[:, 1]
        + 2.0 * np.sin(X_tr[:, 2])
        + 0.3 * rng.standard_normal(500)
    )
    y_val = (
        3.0 * X_val[:, 0]
        - 2.5 * X_val[:, 1]
        + 2.0 * np.sin(X_val[:, 2])
        + 0.3 * rng.standard_normal(250)
    )
    return X_tr, y_tr, X_val, y_val


def _simple_classification_data(
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((500, 15))
    X_val = rng.standard_normal((250, 15))
    eta_tr = 3.0 * X_tr[:, 0] - 2.5 * X_tr[:, 1] + 2.0 * X_tr[:, 2]
    eta_val = 3.0 * X_val[:, 0] - 2.5 * X_val[:, 1] + 2.0 * X_val[:, 2]
    y_tr = (rng.random(500) < 1.0 / (1.0 + np.exp(-eta_tr))).astype(np.int64)
    y_val = (rng.random(250) < 1.0 / (1.0 + np.exp(-eta_val))).astype(np.int64)
    return X_tr, y_tr, X_val, y_val


def test_permutation_requires_val_set() -> None:
    X_tr, y_tr, _, _ = _simple_regression_data()
    with pytest.raises(ValueError, match="requires explicit `X_val` and `y_val`"):
        XGBFeatureSelector(method="permutation").fit(X_tr, y_tr)


def test_permutation_regression_and_classification_scorers() -> None:
    X_tr, y_tr, X_val, y_val = _simple_regression_data()

    def neg_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return -float(mean_squared_error(y_true, y_pred))

    sel_reg = XGBFeatureSelector(
        method="permutation",
        scoring=neg_mse,
        n_repeats=8,
        alpha=0.05,
        random_state=0,
    ).fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    assert np.all(sel_reg.support_[:3])
    assert int(sel_reg.support_[3:].sum()) <= 1
    assert sel_reg.importances_std_ is not None

    Xc_tr, yc_tr, Xc_val, yc_val = _simple_classification_data()
    for sel in [
        XGBFeatureSelector(
            method="permutation",
            scoring="roc_auc",
            n_repeats=6,
            random_state=1,
        ),
        LGBMFeatureSelector(
            method="permutation",
            scoring="neg_log_loss",
            n_repeats=6,
            random_state=1,
        ),
    ]:
        sel.fit(Xc_tr, yc_tr, X_val=Xc_val, y_val=yc_val)
        assert np.all(sel.support_[:3])
        assert int(sel.support_[3:].sum()) <= 1


@pytest.mark.parametrize("importance_type", ["shap", "gain"])
def test_null_importance_eliminates_noise(importance_type: str) -> None:
    X_tr, y_tr, _, _ = _simple_regression_data()
    sel = XGBFeatureSelector(
        estimator=xgb.XGBRegressor(n_estimators=50, max_depth=3, verbosity=0),
        method="null_importance",
        importance_type=importance_type,
        n_iter=25,
        quantile=0.95,
        random_state=42,
    ).fit(X_tr, y_tr)
    assert np.all(sel.support_[:3])
    assert int(sel.support_[3:].sum()) <= 2
    assert sel.null_thresholds_ is not None
    assert sel.p_values_ is not None


def test_rfe_proportional_and_integer_steps_multi_backend() -> None:
    X_tr, y_tr, X_val, y_val = _simple_regression_data()

    sel_xgb = XGBFeatureSelector(
        estimator=xgb.XGBRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.1, verbosity=0
        ),
        method="rfe",
        step=0.25,
        early_stopping_rounds=10,
        rfe_tolerance=0.05,
        random_state=0,
    ).fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    assert sel_xgb.rfe_history_ is not None
    assert len(sel_xgb.rfe_history_) >= 3
    assert np.all(sel_xgb.support_[:3])
    assert int(sel_xgb.support_.sum()) <= 6
    assert sel_xgb.ranking_ is not None

    sel_lgb = LGBMFeatureSelector(
        estimator=lgb.LGBMRegressor(
            n_estimators=120, num_leaves=7, learning_rate=0.1, verbose=-1
        ),
        method="rfe",
        step=3,
        early_stopping_rounds=10,
        rfe_tolerance=0.05,
        random_state=0,
    ).fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    assert np.all(sel_lgb.support_[:3])
    assert int(sel_lgb.support_.sum()) <= 6

    sel_hgb = FeatureSelector(
        estimator=HistGradientBoostingRegressor(max_iter=120, max_depth=3),
        method="rfe",
        step=3,
        early_stopping_rounds=10,
        rfe_tolerance=0.05,
        random_state=0,
    ).fit(X_tr, y_tr)
    assert np.all(sel_hgb.support_[:3])
