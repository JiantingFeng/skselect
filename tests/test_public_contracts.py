"""Regression tests for the documented public interfaces."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from skselect import (
    FeatureSelector,
    make_selection_pipeline,
    select_features,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind", ["pandas", "polars"])
def test_column_alignment_and_histogram_gain(kind):
    rng = np.random.default_rng(15)
    values = rng.normal(size=240)
    raw = {
        "value": values,
        "label": ["x", "y", "z"] * 80,
        "noise": rng.normal(size=240),
    }
    frame = pd.DataFrame(raw) if kind == "pandas" else pl.DataFrame(raw)
    sel = FeatureSelector(
        HistGradientBoostingRegressor(max_iter=20, max_depth=3),
        method="gain",
        preserve_dataframe=True,
        random_state=15,
    ).fit(frame, values)
    assert sel.selected_features_ == ["value"]
    reverse = frame[["noise", "label", "value"]]
    result = sel.transform(reverse)
    assert list(result.columns) == ["value"]
    np.testing.assert_allclose(result.to_numpy()[:, 0], values)
    wrong = (
        frame.rename(columns={"value": "oops"})
        if kind == "pandas"
        else frame.rename({"value": "oops"})
    )
    with pytest.raises(ValueError, match="names must match"):
        sel.transform(wrong)
    with pytest.raises(ValueError, match="names must match"):
        sel.fit(frame, values, X_val=wrong, y_val=values)


def test_mixed_object_array_explicit_types_and_duplicates():
    x = np.array([[0.9, "y"], [0.6, "z"], [0.1, "z"], [0.6, pd.NA]], dtype=object)
    sel = FeatureSelector(
        Ridge(), method="gain", feature_types=["q", "c"], min_features_to_select=2
    ).fit(x, np.array([1.1, 2.1, 3.2, 4.1]))
    selected = sel.transform(x)
    np.testing.assert_allclose(selected[:, 0], [0.9, 0.6, 0.1, 0.6])
    assert np.isnan(selected[3, 1])
    with pytest.raises(ValueError, match="unique"):
        sel.fit(pd.DataFrame(x, columns=["same", "same"]), np.arange(4))
    with pytest.raises(ValueError, match="feature_types"):
        sel.set_params(feature_types=["q", "bad"]).fit(x, np.arange(4))


def test_two_stage_routes_shared_and_override_parameters():
    X = np.random.default_rng(10).normal(size=(160, 12))
    y = 2.0 * X[:, 0] + X[:, 1]
    options = {"alpha": 0.025}
    _, sel = select_features(
        X,
        y,
        "two_stage",
        estimator=Ridge(),
        stage1_method="gain",
        stage1_backend="sklearn",
        stage2_backend="sklearn",
        stage2_method="knockoffs",
        stage2_params=options,
        min_features_to_select=1,
        max_features=1,
        fdr=0.05,
        random_state=5,
        return_selector=True,
    )
    assert options == {"alpha": 0.025}
    assert isinstance(sel.stage2_.estimator, Ridge)
    assert sel.stage2_.fdr == 0.05
    assert sel.stage2_.alpha == 0.025
    assert sel.effective_method_ == "gain->knockoffs"
    assert not sel.raw_support_.any()
    assert sel.n_features_selected_ == 1
    pipe = make_selection_pipeline(
        Ridge(),
        method="two_stage",
        stage1_method="gain",
        stage2_method="knockoffs",
        stage1_estimator=RandomForestRegressor(n_estimators=3, random_state=1),
        selector_estimator=Ridge(),
        random_state=5,
    ).fit(X, y)
    assert pipe.predict(X).shape == (160,)
    assert pipe.named_steps["select"].n_features_selected_ == 1


def test_auto_screen_reserves_holdout_and_weights():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(160, 85))
    y = 3 * X[:, 1] + 0.05 * rng.normal(size=len(X))
    weights = rng.uniform(0.5, 1.5, size=len(X))
    tr, val = train_test_split(np.arange(len(X)), random_state=8, test_size=0.25)
    params = dict(estimator=Ridge(), random_state=8, n_jobs=1, n_repeats=2)
    internal = FeatureSelector(**params).fit(X, y, sample_weight=weights)
    explicit = FeatureSelector(**params).fit(
        X[tr], y[tr], X_val=X[val], y_val=y[val], sample_weight=weights[tr]
    )
    np.testing.assert_allclose(internal.importances_, explicit.importances_)
    np.testing.assert_array_equal(internal.raw_support_, explicit.raw_support_)


def test_unrepresented_class_has_actionable_error():
    X = np.random.default_rng(2).normal(size=(36, 3))
    with pytest.raises(ValueError, match="task='regression'"):
        FeatureSelector(method="cpi", random_state=7).fit(X, np.arange(36))


def test_keyword_only_metric_options_are_not_estimator_arguments():
    X = np.random.default_rng(7).normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int)
    sel = FeatureSelector(
        method="permutation",
        backend="sklearn",
        scoring=accuracy_score,
        n_repeats=2,
        n_jobs=1,
        random_state=5,
    ).fit(X[:80], y[:80], X_val=X[80:], y_val=y[80:])
    assert sel.importances_[0] > 0
    assert np.all(sel.p_values_ > 0)


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/index.md",
        "docs/quickstart.md",
        "docs/gain_comparison.md",
        "docs/agents.md",
        "docs/real_data.md",
    ],
)
def test_documented_recipes_run_independently(path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    recipe = re.compile(r"```python\n(.*?)\n```(?:\n\n```text\n(.*?)\n```)?", re.S)
    blocks = recipe.findall((ROOT / path).read_text())
    assert blocks
    if path == "docs/quickstart.md":
        translated = (ROOT / "docs/quickstart_zh.md").read_text()
        assert blocks == recipe.findall(translated)
    for idx, (source, expected) in enumerate(blocks, 1):
        exec(compile(source, f"{path} example {idx}", "exec"), {})
        output = capsys.readouterr().out.strip()
        if expected:
            assert output == expected


@pytest.mark.parametrize("scoring", ["neg_log_loss", "roc_auc"])
def test_validation_only_missing_values_and_generic_scorers(scoring):
    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(147).normal(size=(140, 2))
    y = (X[:, 0] > 0).astype(int)
    X[100::3, 1] = np.nan
    sel = FeatureSelector(
        LogisticRegression(),
        method="permutation",
        scoring=scoring,
        n_repeats=2,
        n_jobs=1,
        random_state=8,
    ).fit(X[:100], y[:100], X_val=X[100:], y_val=y[100:])
    assert sel.importances_[0] > 0
    assert np.all(np.isfinite(sel.p_values_))


def test_sample_weights_follow_both_stages():
    from skselect import TwoStageFeatureSelector

    rng = np.random.default_rng(1)
    X = rng.normal(size=(350, 8))
    y = X[:, 0] + rng.normal(size=350)
    sel = TwoStageFeatureSelector(
        stage1_method="gain",
        stage1_estimator=Ridge(),
        stage2_estimator=Ridge(),
        stage2_method="knockoffs",
        random_state=1,
    ).fit(X, y, sample_weight=rng.uniform(0.5, 1.0, size=350))
    assert sel.get_support().shape == (8,)


def test_readme_and_metadata_are_portable_to_pypi():
    import tomllib
    from pathlib import PurePosixPath
    from urllib.parse import urlsplit

    readme = (ROOT / "README.md").read_text()
    urls = re.findall(r"\]\(([^)\s]+)\)", readme)
    assert urls and all(urlsplit(url).scheme == "https" for url in urls)
    assert "private release" not in readme.lower()
    assert "python -m pip install skselect" in readme
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert f"img.shields.io/badge/PyPI-v{project['version']}-" in readme
    assert {"Documentation", "Source", "Issues", "Changelog"} <= set(project["urls"])
    for url in urls:
        if url.startswith(project["urls"]["Documentation"]):
            filename = PurePosixPath(urlsplit(url).path).name
            if filename.endswith(".html"):
                assert (ROOT / "docs" / filename.replace(".html", ".md")).is_file()
