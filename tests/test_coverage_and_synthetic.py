"""Additional tests for synthetic data generator, validation errors, and helpers."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.neural_network import MLPRegressor

from skselect import (
    FeatureSelector,
    TwoStageFeatureSelector,
    XGBFeatureSelector,
    make_collinear_synthetic,
)
from skselect._adapters import _DataAdapter, _impute_array, _to_1d_array
from skselect._backends import _build_default_estimator, _infer_task
from skselect._methods_stat import _fit_predict_ridge_gcv, _knockoff_threshold
from skselect._parallel import _adjust_pvalues, _parallel_execute, _resolve_n_jobs


def test_make_collinear_synthetic_regression_and_classification() -> None:
    X_reg, y_reg, meta_reg = make_collinear_synthetic(
        n_samples=600,
        n_features=50,
        n_informative=10,
        n_redundant_collinear=10,
        rho=0.90,
        task="regression",
        random_state=42,
    )
    assert X_reg.shape == (600, 50)
    assert y_reg.shape == (600,)
    assert len(meta_reg["signal_indices"]) == 10
    assert len(meta_reg["collinear_indices"]) == 10
    assert len(meta_reg["noise_indices"]) == 30
    corr = float(np.corrcoef(X_reg[:, 0], X_reg[:, 10])[0, 1])
    assert 0.85 <= corr <= 0.95

    X_clf, y_clf, meta_clf = make_collinear_synthetic(
        n_samples=400,
        n_features=40,
        n_informative=8,
        n_redundant_collinear=6,
        rho=0.85,
        task="classification",
        random_state=7,
    )
    assert X_clf.shape == (400, 40)
    assert set(np.unique(y_clf).tolist()) == {0, 1}
    assert meta_clf["task"] == "classification"

    with pytest.raises(ValueError):
        make_collinear_synthetic(n_informative=2)
    with pytest.raises(ValueError):
        make_collinear_synthetic(
            n_features=10, n_informative=8, n_redundant_collinear=5
        )
    with pytest.raises(ValueError):
        make_collinear_synthetic(rho=1.0)
    with pytest.raises(ValueError):
        make_collinear_synthetic(task="ranking")


def test_adapters_and_validation_edges() -> None:
    adapter = _DataAdapter()
    lf = pl.DataFrame({"a": [1.0, 2.0, np.nan], "b": ["x", "y", None]}).lazy()
    arr = adapter.fit_transform(lf)
    assert arr.shape == (3, 2)
    assert adapter.is_categorical_.tolist() == [False, True]
    assert np.isnan(arr[2, 0]) and np.isnan(arr[2, 1])

    out_pl = adapter.subset_output(lf, np.array([True, True]), sklearn_output="polars")
    assert isinstance(out_pl, pl.DataFrame)

    sub = adapter.subset_adapter([1])
    assert sub.n_features_in_ == 1
    assert sub.feature_types_ == ["c"]

    # Explicit feature_types override and error handling.
    adapter2 = _DataAdapter()
    arr2 = adapter2.fit_transform(
        np.array([[1.0, 0.0], [2.0, 1.0]]), feature_types=["q", "c"]
    )
    assert arr2.shape == (2, 2)
    with pytest.raises(ValueError):
        _DataAdapter().fit_transform(np.ones((2, 2)), feature_types=["q"])
    with pytest.raises(ValueError):
        _DataAdapter().fit_transform(np.ones(4))
    with pytest.raises(ValueError):
        _to_1d_array(np.ones((3, 2)))

    # All-NaN column falls back to 0.0 safely.
    imp = _impute_array(np.array([[np.nan, 1.0], [np.nan, 3.0]]))
    assert np.all(imp[:, 0] == 0.0)
    assert np.all(imp[:, 1] == np.array([1.0, 3.0]))


def _inc(value: int) -> int:
    return value + 1


def test_backends_parallel_and_stat_edges() -> None:
    with pytest.raises(ValueError):
        _infer_task(np.array([0, 1]), None, "bad_task")
    with pytest.raises(ValueError):
        _build_default_estimator("unknown_backend", False)
    with pytest.raises(ValueError):
        _resolve_n_jobs(0)
    assert _resolve_n_jobs(-1) >= 1
    assert _parallel_execute(lambda x: x * 2, []) == []
    assert _parallel_execute(_inc, [1, 2, 3], n_jobs=2, prefer="processes") == [
        2,
        3,
        4,
    ]
    assert np.allclose(
        _adjust_pvalues(np.array([0.02, 0.4]), method="bonferroni"), [0.04, 0.8]
    )
    assert np.allclose(
        _adjust_pvalues(np.array([0.02, 0.4]), method="none"), [0.02, 0.4]
    )
    with pytest.raises(ValueError):
        _adjust_pvalues(np.array([0.1]), method="invalid")

    with pytest.raises(ValueError):
        _knockoff_threshold(np.array([1.0, -1.0]), fdr=0.0)
    with pytest.raises(ValueError):
        _knockoff_threshold(np.array([1.0, -1.0]), offset=2)

    preds, alpha = _fit_predict_ridge_gcv(
        np.zeros((10, 0)), np.ones(10) * 3.0, np.zeros((4, 0))
    )
    assert alpha == 0.0 and np.all(preds == 3.0)

    # Generic estimator without feature_importances_ or coef_ uses fallback sensitivity.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 6))
    y = 2.0 * X[:, 0] + rng.standard_normal(120) * 0.1
    sel_mlp = FeatureSelector(
        estimator=MLPRegressor(
            hidden_layer_sizes=(8,), solver="lbfgs", max_iter=500, random_state=0
        ),
        method="gain",
        random_state=0,
    ).fit(X, y)
    assert sel_mlp.support_.shape == (6,)


def test_selector_and_two_stage_error_guards() -> None:
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 10))
    y = X[:, 0] + 0.1 * rng.standard_normal(80)

    with pytest.raises(ValueError):
        XGBFeatureSelector(method="bad_method").fit(X, y)
    with pytest.raises(ValueError):
        XGBFeatureSelector(method="gain").fit(X, y, X_val=X[:10])
    with pytest.raises(ValueError):
        TwoStageFeatureSelector(sample_split=1.5).fit(X, y)
    with pytest.raises(ValueError):
        TwoStageFeatureSelector(sample_split="bad").fit(X, y)
    with pytest.raises(ValueError):
        TwoStageFeatureSelector(stage1_keep_ratio=0.0).fit(X, y)

    # Custom FeatureSelector instances and stage1_keep_ratio=None path.
    s1 = XGBFeatureSelector(method="gain", random_state=1)
    s2 = XGBFeatureSelector(
        method="knockoffs", fdr=0.2, knockoff_offset=0, random_state=1
    )
    ts = TwoStageFeatureSelector(
        stage1_method=s1,
        stage2_method=s2,
        stage1_keep_ratio=None,
        min_stage1_features=4,
    ).fit(X, y)
    assert ts.fit_transform(X, y).shape[0] == 80
    assert len(ts.get_feature_names_out()) == int(ts.support_.sum())

    # cpi with nan_strategy="impute" exercises imputed Ridge branch.
    X_nan = X.copy()
    X_nan[0, 1] = np.nan
    sel_cpi = XGBFeatureSelector(
        method="cpi",
        cpi_conditional_model="auto",
        nan_strategy="impute",
        n_repeats=4,
        random_state=1,
    ).fit(X_nan, y)
    assert sel_cpi.support_.shape == (10,)
