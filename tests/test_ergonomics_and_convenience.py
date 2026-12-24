"""Tests for ergonomic UX additions: auto mode, convenience API, report, plot."""

from __future__ import annotations

import builtins
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from skselect import (
    FeatureSelector,
    TwoStageFeatureSelector,
    make_collinear_synthetic,
    make_selection_pipeline,
    select_features,
)

matplotlib.use("Agg")


def test_auto_mode_switches_by_dimension() -> None:
    X_small, y_small, _ = make_collinear_synthetic(
        n_samples=350,
        n_features=20,
        n_informative=6,
        n_redundant_collinear=4,
        rho=0.85,
        random_state=1,
    )
    sel_small = FeatureSelector(random_state=1).fit(X_small, y_small)
    assert sel_small.effective_method_ == "cpi"
    assert sel_small.n_features_selected_ == int(sel_small.support_.sum())
    assert len(sel_small.selected_features_) + len(sel_small.dropped_features_) == 20

    X_wide, y_wide, _ = make_collinear_synthetic(
        n_samples=350,
        n_features=95,
        n_informative=6,
        n_redundant_collinear=4,
        rho=0.85,
        random_state=2,
    )
    sel_wide = FeatureSelector(random_state=2).fit(X_wide, y_wide)
    assert sel_wide.effective_method_ == "two_stage_cpi"
    assert sel_wide.support_.shape == (95,)
    assert float(sel_wide.support_[:6].mean()) >= 0.8


def test_beginner_positional_string_guard() -> None:
    X = np.random.default_rng(0).standard_normal((50, 5))
    y = X[:, 0]
    with pytest.raises(TypeError, match="First positional argument"):
        FeatureSelector("cpi").fit(X, y)  # type: ignore[arg-type]


def test_select_features_convenience_and_two_stage() -> None:
    X, y, _ = make_collinear_synthetic(
        n_samples=320,
        n_features=20,
        n_informative=6,
        n_redundant_collinear=4,
        rho=0.80,
        random_state=3,
    )
    cols = [f"col_{i}" for i in range(20)]
    df_pd = pd.DataFrame(X, columns=cols)
    df_pl = pl.DataFrame(X, schema=cols)

    out_pd = select_features(df_pd, y, random_state=3)
    assert isinstance(out_pd, pd.DataFrame)
    assert out_pd.shape[0] == 320

    out_pl, sel_ko = select_features(
        df_pl, y, "knockoffs", knockoff_offset=0, return_selector=True, random_state=3
    )
    assert isinstance(out_pl, pl.DataFrame)
    assert sel_ko.effective_method_ == "knockoffs"
    assert "col_" in sel_ko.report(top_n=5)

    out_ts, sel_ts = select_features(
        df_pd,
        y,
        "two_stage",
        stage1_method="gain",
        stage2_method="cpi",
        stage1_keep_ratio=0.5,
        return_selector=True,
        random_state=3,
    )
    assert isinstance(out_ts, pd.DataFrame)
    assert isinstance(sel_ts, TwoStageFeatureSelector)
    assert len(sel_ts.selected_features_) == sel_ts.n_features_selected_
    assert "TwoStageFeatureSelector" in sel_ts.report(top_n=5)


def test_make_selection_pipeline_cv() -> None:
    X, y, _ = make_collinear_synthetic(
        n_samples=450,
        n_features=20,
        n_informative=6,
        n_redundant_collinear=4,
        rho=0.75,
        task="classification",
        noise_std=0.35,
        random_state=4,
    )
    pipe = make_selection_pipeline(
        HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=4),
        method="gain",
        random_state=4,
    )
    scores = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc")
    assert float(scores.mean()) > 0.72


def test_report_and_plot_importance(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y, _ = make_collinear_synthetic(
        n_samples=260,
        n_features=12,
        n_informative=5,
        n_redundant_collinear=2,
        rho=0.70,
        random_state=5,
    )
    df = pd.DataFrame(X, columns=[f"very_long_feature_name_{i:02d}" for i in range(12)])
    sel = FeatureSelector(method="cpi", fdr=0.15, random_state=5).fit(df, y)
    txt = sel.report(top_n=5)
    assert "very_long_feature_nam..." in txt
    assert "more features omitted" in txt

    ax = sel.plot_importance(top_n=6, title="Custom Title")
    assert ax.get_title() == "Custom Title"

    ts = TwoStageFeatureSelector(
        stage1_method="gain",
        stage2_method="knockoffs",
        stage2_params={"knockoff_offset": 0, "fdr": 0.2},
        stage1_keep_ratio=0.7,
        random_state=5,
    ).fit(df, y)
    ax_ts = ts.plot_importance(top_n=6)
    assert ax_ts is not None

    real_import = builtins.__import__

    def _no_mpl(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("matplotlib"):
            raise ImportError("mocked missing matplotlib")
        return real_import(name, *args, **kwargs)

    import importlib

    real_import_module = importlib.import_module

    def _no_mpl_mod(name: str, package: str | None = None) -> Any:
        if name.startswith("matplotlib"):
            raise ImportError("mocked missing matplotlib")
        return real_import_module(name, package)

    monkeypatch.setattr(builtins, "__import__", _no_mpl)
    monkeypatch.setattr(importlib, "import_module", _no_mpl_mod)
    with pytest.raises(ImportError, match="skselect\\[plotting\\]"):
        sel.plot_importance()
