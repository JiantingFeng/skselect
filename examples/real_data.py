"""Compare held-out performance and selected columns on four real datasets.

Run without arguments for the bundled datasets. Pass --dataset all to also
fetch the two public files pinned below. No observations are written to output.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from skselect import make_selection_pipeline

SEED = 42
SOURCES = {
    "ozone": (
        "https://openml.org/data/v1/download/19484307/ozone.arff",
        "260b854848ec6d8f1869bf3c898ba02fa75d943ed4acd79ed923394f18f1076f",
    ),
    "sonar": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/"
        "connectionist-bench/sonar/sonar.all-data",
        "e90434cdbf00fcf93ffa911fe447ae25606979658e60f1d32e155c3b5240234d",
    ),
}


def _download(name: str) -> str:
    url, checksum = SOURCES[name]
    with urlopen(url, timeout=45) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Unexpected {name} data. Check the source before using it.")
    return payload.decode("utf-8")


def load_data(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    elif name == "wisconsin":
        X, labels = load_breast_cancer(return_X_y=True, as_frame=True)
        y = (labels == 0).astype(int)  # malignant is the positive label
    elif name == "sonar":
        data = pd.read_csv(io.StringIO(_download(name)), header=None)
        y = (data.pop(60) == "M").astype(int)
        data.columns = [f"band_{i:02d}" for i in range(1, 61)]
        X = data
    elif name == "ozone":
        rows = _download(name).split("@data", maxsplit=1)[1]
        data = pd.read_csv(
            io.StringIO(rows), names=[f"V{i}" for i in range(1, 14)], na_values="?"
        ).dropna()
        for column in ["V1", "V2", "V3"]:
            data[column] = data[column].astype("category")
        y = data.pop("V4")
        X = data
    else:
        raise ValueError(f"Unknown dataset {name!r}")
    return X, np.asarray(y)


def evaluate(name: str) -> dict[str, Any]:
    X, y = load_data(name)
    classification = name in ("wisconsin", "sonar")
    task = "classification" if classification else "regression"
    metric = "roc_auc" if classification else "rmse"
    splitter: Any
    if name == "ozone":
        splitter = TimeSeriesSplit(n_splits=5)
    else:
        cls = StratifiedKFold if classification else KFold
        splitter = cls(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y))
    methods = ["all", "gain", "boruta_shap" if name == "ozone" else "cpi"]
    if name == "sonar":
        methods.append("knockoffs")
    rows = []
    for method in methods:
        folds = []
        for i, (train, test) in enumerate(splits):
            model: Any
            if name == "ozone":
                model = HistGradientBoostingRegressor(
                    max_iter=100,
                    max_leaf_nodes=7,
                    min_samples_leaf=5,
                    categorical_features="from_dtype",
                    random_state=SEED + i,
                )
            else:
                predictor = (
                    LogisticRegression(max_iter=1000) if classification else Ridge()
                )
                model = make_pipeline(StandardScaler(), predictor)
            if method != "all":
                model = make_selection_pipeline(
                    model,
                    method=method,
                    task=task,
                    backend="xgboost" if name == "ozone" else "sklearn",
                    preserve_dataframe=True,
                    n_iter=30,
                    n_repeats=10,
                    fdr=0.1,
                    min_features_to_select=1,
                    random_state=SEED + i,
                    n_jobs=4,
                )
            model.fit(X.iloc[train], y[train])
            if classification:
                prob = model.predict_proba(X.iloc[test])[:, 1]
                score = roc_auc_score(y[test], prob)
            else:
                score = root_mean_squared_error(y[test], model.predict(X.iloc[test]))
            if method == "all":
                chosen = list(X.columns)
                raw_count = len(chosen)
            else:
                selector = model.named_steps["select"]
                chosen = selector.selected_features_
                raw_count = int(selector.raw_support_.sum())
            folds.append(
                {
                    "fold": i + 1,
                    "n_train": len(train),
                    "n_test": len(test),
                    "score": float(score),
                    "raw_count": raw_count,
                    "selected": chosen,
                }
            )
        scores = [fold["score"] for fold in folds]
        counts = Counter(col for fold in folds for col in fold["selected"])
        row = {
            "method": method,
            "mean": float(np.mean(scores)),
            "fold_sd": float(np.std(scores, ddof=1)),
            "mean_selected": sum(counts.values()) / len(folds),
            "empty_before_floor": sum(fold["raw_count"] == 0 for fold in folds),
            "frequency": dict(counts.most_common()),
            "folds": folds,
        }
        rows.append(row)
        print(
            f"{name:12s} {method:13s} {metric}={row['mean']:.4f} "
            f"sd={row['fold_sd']:.4f} kept={row['mean_selected']:.1f} "
            f"empty={row['empty_before_floor']}/5"
        )
    return {
        "dataset": name,
        "n": len(X),
        "p": X.shape[1],
        "task": task,
        "metric": metric,
        "seed": SEED,
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("diabetes", "wisconsin", "ozone", "sonar")
    parser.add_argument(
        "--dataset", choices=(*names, "bundled", "all"), default="bundled"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    selected = {"bundled": names[:2], "all": names}.get(args.dataset, (args.dataset,))
    results = [evaluate(name) for name in selected]
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
