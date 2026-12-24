"""Phase 1 tests: adapters, multi-backend TreeSHAP, cloning, and parallelism."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge

from skselect import FeatureSelector, LGBMFeatureSelector, XGBFeatureSelector
from skselect._backends import _extract_importance, _fit_backend_estimator


def test_input_containers_numpy_pandas_polars() -> None:
    X, y = make_regression(
        n_samples=180, n_features=12, n_informative=4, random_state=0
    )
    cols = [f"feat_{i}" for i in range(12)]
    X_pd = pd.DataFrame(X, columns=cols)
    X_pl = pl.DataFrame(X, schema=cols)

    sel_np = XGBFeatureSelector(method="gain", random_state=0).fit(X, y)
    out_np = sel_np.transform(X)
    assert isinstance(out_np, np.ndarray)
    assert out_np.shape == (180, int(sel_np.get_support().sum()))
    assert len(sel_np.get_feature_names_out()) == out_np.shape[1]

    sel_pd = XGBFeatureSelector(
        method="gain", preserve_dataframe=True, random_state=0
    ).fit(X_pd, pd.Series(y))
    out_pd = sel_pd.transform(X_pd)
    assert isinstance(out_pd, pd.DataFrame)
    assert list(out_pd.columns) == list(sel_pd.get_feature_names_out())
    # Reordered columns should align safely.
    reordered = X_pd[list(reversed(cols))]
    out_pd_re = sel_pd.transform(reordered)
    assert out_pd_re.shape == out_pd.shape

    sel_pd_set = XGBFeatureSelector(method="gain", random_state=0).set_output(
        transform="pandas"
    )
    sel_pd_set.fit(X, y)
    assert isinstance(sel_pd_set.transform(X), pd.DataFrame)

    sel_pl = XGBFeatureSelector(
        method="gain", preserve_dataframe=True, random_state=0
    ).fit(X_pl, pl.Series("y", y))
    out_pl = sel_pl.transform(X_pl)
    assert isinstance(out_pl, pl.DataFrame)
    assert out_pl.columns == list(sel_pl.get_feature_names_out())


def test_native_treeshap_shapes_regression_binary_multiclass() -> None:
    X_reg, y_reg = make_regression(n_samples=160, n_features=10, random_state=1)
    X_bin, y_bin = make_classification(
        n_samples=160, n_features=10, n_informative=5, random_state=1
    )
    X_mc, y_mc = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=6,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=1,
    )

    for backend_name, est_reg, est_clf in [
        (
            "xgboost",
            xgb.XGBRegressor(n_estimators=20, max_depth=3, n_jobs=1, verbosity=0),
            xgb.XGBClassifier(n_estimators=20, max_depth=3, n_jobs=1, verbosity=0),
        ),
        (
            "lightgbm",
            lgb.LGBMRegressor(n_estimators=20, num_leaves=7, n_jobs=1, verbose=-1),
            lgb.LGBMClassifier(n_estimators=20, num_leaves=7, n_jobs=1, verbose=-1),
        ),
    ]:
        m_reg = _fit_backend_estimator(est_reg, X_reg, y_reg, single_thread=True)
        shap_reg = _extract_importance(m_reg, X_reg, "shap")
        assert shap_reg.shape == (10,), backend_name
        assert np.all(shap_reg >= 0.0)
        assert float(shap_reg.sum()) > 0.0

        m_bin = _fit_backend_estimator(est_clf, X_bin, y_bin, single_thread=True)
        shap_bin = _extract_importance(m_bin, X_bin, "shap")
        assert shap_bin.shape == (10,), backend_name
        assert np.all(shap_bin >= 0.0)
        assert float(shap_bin.sum()) > 0.0

        m_mc = _fit_backend_estimator(est_clf, X_mc, y_mc, single_thread=True)
        shap_mc = _extract_importance(m_mc, X_mc, "shap")
        assert shap_mc.shape == (10,), backend_name
        assert np.all(shap_mc >= 0.0)
        assert float(shap_mc.sum()) > 0.0


@pytest.mark.parametrize(
    "estimator",
    [
        xgb.XGBClassifier(n_estimators=25, max_depth=3, n_jobs=1, verbosity=0),
        lgb.LGBMClassifier(n_estimators=25, num_leaves=7, n_jobs=1, verbose=-1),
        HistGradientBoostingClassifier(max_iter=25, max_depth=3, random_state=0),
        RandomForestClassifier(n_estimators=25, max_depth=4, random_state=0),
        LogisticRegression(max_iter=500),
    ],
)
def test_multi_backend_fit_and_clone_immutability(estimator: object) -> None:
    X, y = make_classification(
        n_samples=180, n_features=12, n_informative=4, random_state=2
    )
    # Non-zero-indexed string labels verify LabelEncoder integration.
    y_labels = np.where(y == 1, "pos", "neg")
    sel = FeatureSelector(estimator=estimator, method="gain", random_state=2)
    sel.fit(X, y_labels)
    assert sel.support_.shape == (12,)
    assert int(sel.support_.sum()) >= 1
    # Original user estimator must remain unfitted.
    assert not hasattr(estimator, "classes_")

    cloned = clone(sel)
    assert not hasattr(cloned, "support_")
    cloned.fit(X, y_labels)
    assert np.array_equal(cloned.support_, sel.support_)


def test_lgbm_and_sklearn_regression_selectors() -> None:
    X, y = make_regression(
        n_samples=180, n_features=10, n_informative=4, random_state=3
    )
    sel_lgb = LGBMFeatureSelector(
        method="gain",
        estimator=lgb.LGBMRegressor(n_estimators=30, num_leaves=7, verbose=-1),
        random_state=3,
    ).fit(X, y)
    assert sel_lgb.backend_ == "lightgbm"
    assert int(sel_lgb.support_.sum()) >= 1

    sel_hgb = FeatureSelector(
        estimator=HistGradientBoostingRegressor(max_iter=30, max_depth=3),
        method="gain",
        random_state=3,
    ).fit(X, y)
    assert sel_hgb.backend_ == "sklearn_histgb"

    sel_ridge = FeatureSelector(
        estimator=Ridge(alpha=1.0),
        method="gain",
        random_state=3,
    ).fit(X, y)
    assert sel_ridge.backend_ == "sklearn"
    assert float(sel_ridge.importances_.sum()) > 0.0


def test_parallel_determinism_across_n_jobs() -> None:
    X, y = make_regression(
        n_samples=200, n_features=15, n_informative=4, noise=0.3, random_state=4
    )
    s1 = XGBFeatureSelector(
        estimator=xgb.XGBRegressor(
            n_estimators=25, max_depth=3, tree_method="hist", verbosity=0
        ),
        method="null_importance",
        n_iter=12,
        n_jobs=1,
        random_state=123,
    ).fit(X, y)
    s4 = XGBFeatureSelector(
        estimator=xgb.XGBRegressor(
            n_estimators=25, max_depth=3, tree_method="hist", verbosity=0
        ),
        method="null_importance",
        n_iter=12,
        n_jobs=4,
        random_state=123,
    ).fit(X, y)
    np.testing.assert_allclose(s1.importances_, s4.importances_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s1.p_values_, s4.p_values_, rtol=1e-6, atol=1e-6)
    assert np.array_equal(s1.support_, s4.support_)
