"""Phase 5 tests: TwoStage pipeline, sklearn Pipeline, NaNs, and categoricals."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from skselect import (
    FeatureSelector,
    LGBMFeatureSelector,
    TwoStageFeatureSelector,
    XGBFeatureSelector,
)


def _make_reg_with_nans(
    seed: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((360, 14))
    X_val = rng.standard_normal((160, 14))
    y_tr = (
        2.8 * X_tr[:, 0]
        - 2.4 * X_tr[:, 1]
        + 1.8 * X_tr[:, 2]
        + 0.3 * rng.standard_normal(360)
    )
    y_val = (
        2.8 * X_val[:, 0]
        - 2.4 * X_val[:, 1]
        + 1.8 * X_val[:, 2]
        + 0.3 * rng.standard_normal(160)
    )
    mask_tr = rng.random(X_tr.shape) < 0.15
    mask_val = rng.random(X_val.shape) < 0.15
    X_tr[mask_tr] = np.nan
    X_val[mask_val] = np.nan
    return X_tr, y_tr, X_val, y_val


def _make_cat_dataframes(
    seed: int = 60,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray
]:
    rng = np.random.default_rng(seed)
    n_tr, n_val = 400, 180
    levels = np.array(["alpha", "beta", "gamma", "delta"])
    cat_tr = levels[rng.integers(0, 4, size=n_tr)]
    cat_val = levels[rng.integers(0, 4, size=n_val)]
    cat_effect = {"alpha": -2.5, "beta": -0.5, "gamma": 1.0, "delta": 2.8}

    num_tr = rng.standard_normal((n_tr, 9))
    num_val = rng.standard_normal((n_val, 9))
    y_tr = (
        2.4 * num_tr[:, 0]
        + np.array([cat_effect[c] for c in cat_tr])
        + 0.4 * rng.standard_normal(n_tr)
    )
    y_val = (
        2.4 * num_val[:, 0]
        + np.array([cat_effect[c] for c in cat_val])
        + 0.4 * rng.standard_normal(n_val)
    )
    # Inject unseen category into validation to confirm safe NaN mapping.
    cat_val_unseen = cat_val.copy()
    cat_val_unseen[0] = "unseen_level"

    cols = [f"num_{i}" for i in range(9)] + ["cat_sig"]
    pd_tr = pd.DataFrame(num_tr, columns=cols[:-1])
    pd_tr["cat_sig"] = pd.Categorical(cat_tr)
    pd_val = pd.DataFrame(num_val, columns=cols[:-1])
    pd_val["cat_sig"] = pd.Categorical(cat_val_unseen)

    pl_tr = pl.DataFrame(num_tr, schema=cols[:-1]).with_columns(
        pl.Series("cat_sig", cat_tr.tolist()).cast(pl.Categorical)
    )
    pl_val = pl.DataFrame(num_val, schema=cols[:-1]).with_columns(
        pl.Series("cat_sig", cat_val_unseen.tolist()).cast(pl.Categorical)
    )
    return pd_tr, pd_val, pl_tr, pl_val, y_tr, y_val


def test_cross_backend_two_stage_and_sklearn_pipeline() -> None:
    rng = np.random.default_rng(77)
    X = rng.standard_normal((400, 30))
    eta = 2.6 * X[:, 0] - 2.3 * X[:, 1] + 2.1 * X[:, 2] + 1.8 * X[:, 3]
    y = (rng.random(400) < 1.0 / (1.0 + np.exp(-eta))).astype(np.int64)

    # LightGBM coarse screening -> XGBoost fine CPI -> LogisticRegression in Pipeline.
    pipe = Pipeline(
        [
            (
                "select",
                TwoStageFeatureSelector(
                    stage1_method="gain",
                    stage1_backend="lightgbm",
                    stage1_keep_ratio=0.35,
                    stage2_method="cpi",
                    stage2_backend="xgboost",
                    stage2_params={"n_repeats": 5, "fdr": 0.15},
                    min_stage1_features=6,
                    sample_split=0.45,
                    random_state=77,
                ),
            ),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    pipe.fit(X, y)
    selector = pipe.named_steps["select"]
    assert int(selector.stage1_support_.sum()) == 10
    assert int(selector.support_.sum()) >= 3
    scores = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc")
    assert float(scores.mean()) > 0.85

    summary_df = selector.summary()
    assert isinstance(summary_df, pd.DataFrame)
    assert len(summary_df) == 30

    # Also verify XGBoost + LightGBM downstream pipelines work directly.
    p_xgb = Pipeline(
        [
            (
                "select",
                TwoStageFeatureSelector(
                    stage1_method="null_importance",
                    stage1_estimator=lgb.LGBMClassifier(
                        n_estimators=25, num_leaves=7, verbose=-1
                    ),
                    stage1_params={"n_iter": 8},
                    stage2_method="boruta_shap",
                    stage2_estimator=xgb.XGBClassifier(
                        n_estimators=25, max_depth=3, verbosity=0
                    ),
                    stage2_params={"n_iter": 10},
                    stage1_keep_ratio=0.3,
                    random_state=5,
                ),
            ),
            ("model", xgb.XGBClassifier(n_estimators=25, max_depth=3, verbosity=0)),
        ]
    )
    p_xgb.fit(X, y)
    assert p_xgb.predict(X).shape == (400,)


@pytest.mark.parametrize(
    "method",
    [
        "gain",
        "permutation",
        "null_importance",
        "rfe",
        "boruta_shap",
        "knockoffs",
        "cpi",
    ],
)
def test_missing_values_all_methods(method: str) -> None:
    X_tr, y_tr, X_val, y_val = _make_reg_with_nans()
    sel = XGBFeatureSelector(
        estimator=xgb.XGBRegressor(n_estimators=30, max_depth=3, verbosity=0),
        method=method,
        n_iter=8,
        n_repeats=4,
        step=0.4,
        fdr=0.2,
        knockoff_offset=0,
        random_state=50,
    )
    sel.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    assert sel.support_.shape == (14,)
    assert np.all(np.isfinite(sel.importances_))

    # Generic sklearn estimator lacking native NaN support also succeeds.
    if method == "gain":
        sel_rf = FeatureSelector(
            estimator=RandomForestRegressor(n_estimators=20, max_depth=4),
            method="gain",
            random_state=50,
        ).fit(X_tr, y_tr)
        assert int(sel_rf.support_.sum()) >= 1


@pytest.mark.parametrize(
    "method",
    [
        "gain",
        "permutation",
        "null_importance",
        "rfe",
        "boruta_shap",
        "knockoffs",
        "cpi",
    ],
)
def test_categorical_pandas_and_polars_all_methods(method: str) -> None:
    pd_tr, pd_val, pl_tr, pl_val, y_tr, y_val = _make_cat_dataframes()

    sel_xgb = XGBFeatureSelector(
        estimator=xgb.XGBRegressor(n_estimators=35, max_depth=3, verbosity=0),
        method=method,
        n_iter=8,
        n_repeats=4,
        step=0.4,
        fdr=0.2,
        knockoff_offset=0,
        enable_categorical=True,
        random_state=60,
    ).fit(pd_tr, y_tr, X_val=pd_val, y_val=y_val)
    assert sel_xgb.support_.shape == (10,)
    assert sel_xgb.adapter_.is_categorical_[-1]

    if method in ("gain", "boruta_shap", "cpi"):
        sel_lgb = LGBMFeatureSelector(
            estimator=lgb.LGBMRegressor(n_estimators=35, num_leaves=7, verbose=-1),
            method=method,
            n_iter=8,
            n_repeats=4,
            enable_categorical=True,
            preserve_dataframe=True,
            random_state=60,
        ).fit(pl_tr, y_tr, X_val=pl_val, y_val=y_val)
        transformed = sel_lgb.transform(pl_val)
        assert isinstance(transformed, pl.DataFrame)


def test_cardinality_bounds_and_histgb_categorical() -> None:
    rng = np.random.default_rng(88)
    X = pd.DataFrame(
        {
            "x0": rng.standard_normal(200),
            "x1": rng.standard_normal(200),
            "x2": rng.standard_normal(200),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=200)),
        }
    )
    y = ((X["x0"] + (X["cat"] == "c").astype(float)) > 0.3).astype(int).to_numpy()
    sel = FeatureSelector(
        estimator=HistGradientBoostingClassifier(max_iter=20, max_depth=3),
        method="gain",
        min_features_to_select=2,
        max_features=2,
        random_state=88,
    ).fit(X, y)
    assert int(sel.support_.sum()) == 2
