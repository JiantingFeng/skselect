"""Paired comparisons against XGBoost's native average gain.

The synthetic comparison requires only skselect[xgboost]. Use --real for the
four real datasets, with real_data.py beside this script and pandas installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)
from xgboost import XGBClassifier, XGBRegressor

from skselect import XGBFeatureSelector, make_collinear_synthetic


def gain_scores(model: Any, kind: str) -> np.ndarray:
    """Restore zero scores for columns absent from all splits."""
    booster = model.get_booster()
    names = booster.feature_names or [f"f{i}" for i in range(model.n_features_in_)]
    scores = booster.get_score(importance_type=kind)
    return np.array([scores.get(k, 0.0) for k in names])


def native_mask(model: Any) -> np.ndarray:
    """Use the standard mean threshold on native average split gain."""
    gain = gain_scores(model, "gain")
    if gain.sum() > 0:
        np.testing.assert_allclose(
            model.feature_importances_, gain / gain.sum(), rtol=1e-5, atol=1e-8
        )
    return SelectFromModel(model, prefit=True, threshold="mean").get_support()


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def synthetic(rho: float, seed: int) -> dict[str, Any]:
    X, y, meta = make_collinear_synthetic(n_samples=1400, rho=rho, random_state=seed)
    cpi = XGBFeatureSelector(method="cpi", fdr=0.10, n_jobs=4, random_state=seed)
    cpi.fit(X[:1000], y[:1000], X_val=X[1000:], y_val=y[1000:])
    model = cpi.fitted_estimator_
    total = gain_scores(model, "total_gain")
    masks = {
        "native_gain": native_mask(model),
        "total_gain": total > total.mean(),
        "matched_gain": top_k(gain_scores(model, "gain"), cpi.n_features_selected_),
        "cpi": cpi.get_support(),
    }
    # A separate baseline gives gain all the rows available to CPI.
    from sklearn.base import clone

    masks["full_gain"] = native_mask(clone(model).fit(X, y))
    rows = {}
    for name, mask in masks.items():
        rows[name] = {
            "selected": np.flatnonzero(mask).tolist(),
            "signals": int(mask[meta["signal_indices"]].sum()),
            "proxies": int(mask[meta["collinear_indices"]].sum()),
            "noise": int(mask[meta["noise_indices"]].sum()),
        }
    return {"rho": rho, "seed": seed, "methods": rows}


def compare_real(name: str) -> dict[str, Any]:
    from real_data import load_data

    X, y = load_data(name)
    clf = name in {"sonar", "wisconsin"}
    splitter: Any
    if name == "ozone":
        splitter = TimeSeriesSplit(n_splits=5)
    else:
        splitter = (StratifiedKFold if clf else KFold)(
            n_splits=5, shuffle=True, random_state=42
        )
    folds = []
    for i, (train, test) in enumerate(splitter.split(X, y)):
        seed = 42 + i
        if name == "ozone":
            split = int(len(train) * 0.75)
            fit_rows, val = train[:split], train[split:]
        else:
            fit_rows, val = train_test_split(
                train,
                test_size=0.25,
                random_state=seed,
                stratify=y[train] if clf else None,
            )
        params = dict(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bynode=0.7,
            tree_method="hist",
            importance_type="gain",
            enable_categorical=True,
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
        estimator = XGBClassifier if clf else XGBRegressor
        fitted = estimator(**params).fit(X.iloc[train], y[train])
        total = gain_scores(fitted, "total_gain")
        masks = {
            "all": np.ones(X.shape[1], dtype=bool),
            "native_gain": native_mask(fitted),
            "total_gain": total > total.mean(),
        }
        for method in ("rfe", "null_importance", "boruta_shap", "cpi"):
            selector = XGBFeatureSelector(
                estimator(**params),
                method=method,
                n_jobs=4,
                random_state=seed,
                n_iter=30,
                n_repeats=10,
                step=0.2,
                fdr=0.1,
                scoring="roc_auc" if clf else "neg_root_mean_squared_error",
            )
            if method in {"cpi", "rfe"}:
                selector.fit(
                    X.iloc[fit_rows], y[fit_rows], X_val=X.iloc[val], y_val=y[val]
                )
            else:
                selector.fit(X.iloc[train], y[train])
            masks[method] = selector.get_support()
        results = {}
        for method, mask in masks.items():
            cols = list(X.columns[mask])
            if cols:
                model = estimator(**params).fit(X.iloc[train][cols], y[train])
                held_out = X.iloc[test][cols]
                pred = (
                    model.predict_proba(held_out)[:, 1]
                    if clf
                    else model.predict(held_out)
                )
            else:
                # Score abstentions honestly without forcing in a feature.
                pred = np.full(len(test), np.mean(y[train]))
            score = (roc_auc_score if clf else root_mean_squared_error)(y[test], pred)
            results[method] = {"selected": cols, "score": float(score)}
        folds.append(
            {
                "fold": i + 1,
                "n_train": len(train),
                "n_test": len(test),
                "methods": results,
            }
        )
    return {"dataset": name, "metric": "auc" if clf else "rmse", "folds": folds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real",
        action="store_true",
        help="Download Sonar and Ozone and run four real-data comparisons",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.real:
        results = []
        for dataset in ("diabetes", "wisconsin", "sonar", "ozone"):
            record = compare_real(dataset)
            results.append(record)
            for name in record["folds"][0]["methods"]:
                rows = [fold["methods"][name] for fold in record["folds"]]
                print(
                    dataset,
                    name,
                    np.mean([m["score"] for m in rows]),
                    np.mean([len(m["selected"]) for m in rows]),
                )
    else:
        results = []
        for rho in (0.0, 0.5, 0.85, 0.90, 0.95):
            records = [synthetic(rho, 1000 * round(rho * 100) + i) for i in range(12)]
            results.extend(records)
            for name in records[0]["methods"]:
                values = [r["methods"][name] for r in records]
                print(
                    rho,
                    name,
                    {
                        k: float(np.mean([v[k] for v in values]))
                        for k in ("signals", "proxies", "noise")
                    },
                )
    if args.output:
        args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
