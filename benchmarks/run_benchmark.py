"""Automated synthetic benchmark suite for skselect."""

from __future__ import annotations

import csv
import json
import platform
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor

from skselect import (
    FeatureSelector,
    TwoStageFeatureSelector,
    make_collinear_synthetic,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _evaluate_mask(support: np.ndarray, meta: dict[str, Any]) -> dict[str, float]:
    sig_idx = set(meta["signal_indices"].tolist())
    col_idx = set(meta["collinear_indices"].tolist())
    selected = set(np.flatnonzero(support).tolist())

    tp = len(selected & sig_idx)
    fp = len(selected - sig_idx)
    col_fp = len(selected & col_idx)

    power = tp / max(1, len(sig_idx))
    fdr = fp / len(selected) if selected else 0.0
    col_fpr = col_fp / max(1, len(col_idx))
    precision = tp / len(selected) if selected else 0.0
    f1 = (2.0 * precision * power / (precision + power)) if (precision + power) else 0.0
    return {
        "power": float(power),
        "fdr": float(fdr),
        "collinear_fpr": float(col_fpr),
        "f1": float(f1),
        "n_selected": float(len(selected)),
    }


def _make_xgb(seed: int, n_estimators: int = 120) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bynode=0.7,
        tree_method="hist",
        verbosity=0,
        random_state=seed,
        n_jobs=1,
    )


def _method_factories(
    n_jobs: int,
) -> dict[str, Callable[[int], Any]]:
    return {
        "gain": lambda s: FeatureSelector(
            estimator=_make_xgb(s), method="gain", n_jobs=n_jobs, random_state=s
        ),
        "permutation": lambda s: FeatureSelector(
            estimator=_make_xgb(s),
            method="permutation",
            n_repeats=8,
            alpha=0.05,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "null_importance": lambda s: FeatureSelector(
            estimator=_make_xgb(s, n_estimators=90),
            method="null_importance",
            importance_type="shap",
            n_iter=35,
            quantile=0.95,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "rfe": lambda s: FeatureSelector(
            estimator=_make_xgb(s, n_estimators=120),
            method="rfe",
            step=0.15,
            early_stopping_rounds=12,
            rfe_tolerance=0.02,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "boruta_shap": lambda s: FeatureSelector(
            estimator=_make_xgb(s, n_estimators=90),
            method="boruta_shap",
            n_iter=35,
            shadow_quantile=1.0,
            alpha=0.05,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "knockoffs": lambda s: FeatureSelector(
            estimator=_make_xgb(s, n_estimators=150),
            method="knockoffs",
            fdr=0.10,
            knockoff_solver="mvr",
            knockoff_offset=0,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "knockoffs_plus": lambda s: FeatureSelector(
            estimator=_make_xgb(s, n_estimators=150),
            method="knockoffs",
            fdr=0.10,
            knockoff_solver="mvr",
            knockoff_offset=1,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "cpi": lambda s: FeatureSelector(
            estimator=_make_xgb(s, n_estimators=140),
            method="cpi",
            cpi_conditional_model="ridge",
            n_repeats=10,
            fdr=0.10,
            n_jobs=n_jobs,
            random_state=s,
        ),
        "two_stage_knockoffs": lambda s: TwoStageFeatureSelector(
            stage1_method="gain",
            stage1_estimator=_make_xgb(s, n_estimators=80),
            stage1_keep_ratio=0.35,
            stage2_method="knockoffs",
            stage2_estimator=_make_xgb(s + 1, n_estimators=150),
            stage2_params={"fdr": 0.10, "knockoff_solver": "mvr", "knockoff_offset": 1},
            n_jobs=n_jobs,
            random_state=s,
        ),
        "two_stage_cpi": lambda s: TwoStageFeatureSelector(
            stage1_method="null_importance",
            stage1_estimator=_make_xgb(s, n_estimators=80),
            stage1_params={"n_iter": 25},
            stage1_keep_ratio=0.35,
            stage2_method="cpi",
            stage2_estimator=_make_xgb(s + 1, n_estimators=140),
            stage2_params={
                "cpi_conditional_model": "ridge",
                "n_repeats": 10,
                "fdr": 0.1,
            },
            n_jobs=n_jobs,
            random_state=s,
        ),
    }


def _aggregate(records: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    n = len(records)
    for key in ("power", "fdr", "collinear_fpr", "f1", "n_selected", "time_s"):
        vals = np.array([r[key] for r in records], dtype=np.float64)
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_se"] = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_collinearity_sweep(
    n_seeds: int = 12, n_jobs: int = 16, *, runs: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    rhos = [0.0, 0.50, 0.85, 0.90, 0.95]
    factories = _method_factories(n_jobs)
    rows: list[dict[str, Any]] = []

    for rho in rhos:
        print(f"[Suite A] rho={rho:.2f} ({n_seeds} seeds)...", flush=True)
        for method_name, builder in factories.items():
            recs: list[dict[str, float]] = []
            for seed_i in range(n_seeds):
                seed = 1000 * int(round(rho * 100)) + seed_i
                X_all, y_all, meta = make_collinear_synthetic(
                    n_samples=1400,
                    n_features=80,
                    n_informative=10,
                    n_redundant_collinear=10,
                    rho=rho,
                    task="regression",
                    noise_std=0.5,
                    random_state=seed,
                )
                X_tr, X_val = X_all[:1000], X_all[1000:]
                y_tr, y_val = y_all[:1000], y_all[1000:]
                sel = builder(seed)
                t0 = time.perf_counter()
                sel.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
                dt = time.perf_counter() - t0
                metrics = _evaluate_mask(sel.get_support(), meta)
                metrics["time_s"] = dt
                recs.append(metrics)
                if runs is not None:
                    runs.append(
                        {
                            "suite": "A",
                            "rho": rho,
                            "method": method_name,
                            "seed": seed,
                            "selected": sel.get_support(indices=True).tolist(),
                            **metrics,
                        }
                    )
            agg = _aggregate(recs)
            row: dict[str, Any] = {"rho": rho, "method": method_name, **agg}
            rows.append(row)
            print(
                f"  {method_name:20s} power={agg['power_mean']:.3f} "
                f"fdr={agg['fdr_mean']:.3f} col_fpr={agg['collinear_fpr_mean']:.3f} "
                f"time={agg['time_s_mean']:.2f}s",
                flush=True,
            )
    return rows


def run_backend_comparison(
    n_seeds: int = 8, n_jobs: int = 16, *, runs: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    print(
        f"[Suite A2] Cross-backend comparison at rho=0.90 ({n_seeds} seeds)...",
        flush=True,
    )
    backends: dict[str, Callable[[int], Any]] = {
        "xgboost": lambda s: _make_xgb(s, n_estimators=120),
        "lightgbm": lambda s: lgb.LGBMRegressor(
            n_estimators=120,
            num_leaves=15,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            verbose=-1,
            random_state=s,
            n_jobs=1,
        ),
        "sklearn_histgb": lambda s: HistGradientBoostingRegressor(
            max_iter=120, max_depth=5, learning_rate=0.08, random_state=s
        ),
    }
    rows: list[dict[str, Any]] = []
    for backend_name, est_fn in backends.items():
        for method_name, extra_cfg in [
            ("gain", {}),
            ("boruta_shap", {}),
            ("knockoffs", {"knockoff_offset": 0}),
            ("knockoffs_plus", {"knockoff_offset": 1}),
            ("cpi", {}),
        ]:
            actual_method = (
                "knockoffs" if method_name == "knockoffs_plus" else method_name
            )
            recs: list[dict[str, float]] = []
            for seed_i in range(n_seeds):
                seed = 5000 + seed_i
                X_all, y_all, meta = make_collinear_synthetic(
                    n_samples=1400,
                    n_features=80,
                    n_informative=10,
                    n_redundant_collinear=10,
                    rho=0.90,
                    task="regression",
                    noise_std=0.5,
                    random_state=seed,
                )
                X_tr, X_val = X_all[:1000], X_all[1000:]
                y_tr, y_val = y_all[:1000], y_all[1000:]
                sel = FeatureSelector(
                    estimator=est_fn(seed),
                    method=actual_method,
                    n_iter=30,
                    n_repeats=8,
                    fdr=0.10,
                    cpi_conditional_model="ridge",
                    n_jobs=n_jobs,
                    random_state=seed,
                    **extra_cfg,
                )
                t0 = time.perf_counter()
                sel.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
                dt = time.perf_counter() - t0
                metrics = _evaluate_mask(sel.get_support(), meta)
                metrics["time_s"] = dt
                recs.append(metrics)
                if runs is not None:
                    runs.append(
                        {
                            "suite": "A2",
                            "backend": backend_name,
                            "method": method_name,
                            "seed": seed,
                            "selected": sel.get_support(indices=True).tolist(),
                            **metrics,
                        }
                    )
            agg = _aggregate(recs)
            rows.append({"backend": backend_name, "method": method_name, **agg})
            print(
                f"  {backend_name:15s} {method_name:14s} power={agg['power_mean']:.3f} "
                f"fdr={agg['fdr_mean']:.3f} col_fpr={agg['collinear_fpr_mean']:.3f} "
                f"time={agg['time_s_mean']:.2f}s",
                flush=True,
            )
    return rows


def run_fdr_calibration(
    n_seeds: int = 16, n_jobs: int = 16, *, runs: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    q_values = [0.05, 0.10, 0.15, 0.20, 0.25]
    rows: list[dict[str, Any]] = []
    print(f"[Suite B] FDR calibration at rho=0.85 ({n_seeds} seeds)...", flush=True)
    for q in q_values:
        for method_name, cfg in [
            ("knockoffs", {"method": "knockoffs", "knockoff_offset": 0}),
            ("knockoffs_plus", {"method": "knockoffs", "knockoff_offset": 1}),
            (
                "cpi",
                {"method": "cpi", "cpi_conditional_model": "ridge", "n_repeats": 10},
            ),
        ]:
            recs: list[dict[str, float]] = []
            for seed_i in range(n_seeds):
                seed = 9000 + int(round(q * 100)) * 100 + seed_i
                X_all, y_all, meta = make_collinear_synthetic(
                    n_samples=1600,
                    n_features=60,
                    n_informative=12,
                    n_redundant_collinear=8,
                    rho=0.85,
                    task="regression",
                    noise_std=0.5,
                    random_state=seed,
                )
                X_tr, X_val = X_all[:1100], X_all[1100:]
                y_tr, y_val = y_all[:1100], y_all[1100:]
                sel = FeatureSelector(
                    estimator=_make_xgb(seed, n_estimators=150),
                    fdr=q,
                    n_jobs=n_jobs,
                    random_state=seed,
                    **cfg,
                )
                t0 = time.perf_counter()
                sel.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
                dt = time.perf_counter() - t0
                metrics = _evaluate_mask(sel.get_support(), meta)
                metrics["time_s"] = dt
                recs.append(metrics)
                if runs is not None:
                    runs.append(
                        {
                            "suite": "B",
                            "target_q": q,
                            "method": method_name,
                            "seed": seed,
                            "selected": sel.get_support(indices=True).tolist(),
                            **metrics,
                        }
                    )
            agg = _aggregate(recs)
            rows.append({"target_q": q, "method": method_name, **agg})
            print(
                f"  q={q:.2f} {method_name:15s} emp_fdr={agg['fdr_mean']:.3f} "
                f"power={agg['power_mean']:.3f} "
                f"col_fpr={agg['collinear_fpr_mean']:.3f}",
                flush=True,
            )
    return rows


def run_runtime_profile(
    n_jobs: int = 16, *, runs: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    grid = [(500, 50), (1500, 100), (3000, 200)]
    factories = _method_factories(n_jobs)
    rows: list[dict[str, Any]] = []
    print("[Suite C] Runtime scalability profile...", flush=True)
    for n_samples, n_features in grid:
        n_val = max(200, int(0.3 * n_samples))
        X_all, y_all, meta = make_collinear_synthetic(
            n_samples=n_samples + n_val,
            n_features=n_features,
            n_informative=10,
            n_redundant_collinear=10,
            rho=0.90,
            task="regression",
            noise_std=0.5,
            random_state=2026,
        )
        X_tr, X_val = X_all[:n_samples], X_all[n_samples:]
        y_tr, y_val = y_all[:n_samples], y_all[n_samples:]
        for method_name, builder in factories.items():
            sel = builder(2026)
            t0 = time.perf_counter()
            sel.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
            dt = time.perf_counter() - t0
            metrics = _evaluate_mask(sel.get_support(), meta)
            if runs is not None:
                runs.append(
                    {
                        "suite": "C",
                        "n_samples": n_samples,
                        "n_features": n_features,
                        "method": method_name,
                        "seed": 2026,
                        "time_s": dt,
                        "selected": sel.get_support(indices=True).tolist(),
                        **metrics,
                    }
                )
            rows.append(
                {
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "method": method_name,
                    "time_s": float(dt),
                    "power": metrics["power"],
                    "fdr": metrics["fdr"],
                }
            )
            print(
                f"  N={n_samples:4d} P={n_features:3d} {method_name:20s} "
                f"time={dt:.2f}s power={metrics['power']:.3f} fdr={metrics['fdr']:.3f}",
                flush=True,
            )
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    runs: list[dict[str, Any]] = []
    collinearity = run_collinearity_sweep(n_seeds=12, n_jobs=16, runs=runs)
    backends = run_backend_comparison(n_seeds=8, n_jobs=16, runs=runs)
    fdr_cal = run_fdr_calibration(n_seeds=16, n_jobs=16, runs=runs)
    runtime = run_runtime_profile(n_jobs=16, runs=runs)
    total_s = time.perf_counter() - t_start

    _write_csv(RESULTS_DIR / "collinearity_summary.csv", collinearity)
    _write_csv(RESULTS_DIR / "backend_comparison.csv", backends)
    _write_csv(RESULTS_DIR / "fdr_calibration.csv", fdr_cal)
    _write_csv(RESULTS_DIR / "runtime_profile.csv", runtime)
    payload = {
        "versions": {
            "python": platform.python_version(),
            **{
                pkg: version(pkg)
                for pkg in (
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "xgboost",
                    "lightgbm",
                    "skselect",
                )
            },
        },
        "total_runtime_s": total_s,
        "collinearity_summary": collinearity,
        "backend_comparison": backends,
        "fdr_calibration": fdr_cal,
        "runtime_profile": runtime,
    }
    (RESULTS_DIR / "replicates.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in runs),
        encoding="utf-8",
    )
    (RESULTS_DIR / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"Benchmark completed in {total_s:.1f}s -> {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
