"""Adversarial synthetic data generator for feature selection benchmarks."""

from __future__ import annotations

from typing import Any

import numpy as np


def make_collinear_synthetic(
    n_samples: int = 1200,
    n_features: int = 80,
    n_informative: int = 10,
    n_redundant_collinear: int = 10,
    rho: float = 0.90,
    task: str = "regression",
    noise_std: float = 0.5,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate synthetic data with true signals, collinear proxies, and noise.

    True causal signals include linear terms, smooth nonlinear terms
    (``sin(pi * x)``, ``x**2 - 1``), and pairwise interactions. Redundant
    collinear features satisfy ``X_red = rho * X_sig + sqrt(1 - rho**2) * eta``
    so that ``Y _|_ X_red | X_sig``.
    """
    if n_informative < 4:
        raise ValueError("`n_informative` must be >= 4.")
    if n_informative + n_redundant_collinear > n_features:
        raise ValueError(
            "`n_informative + n_redundant_collinear` cannot exceed `n_features`."
        )
    if not 0.0 <= rho < 1.0:
        raise ValueError("`rho` must be in [0, 1).")
    if task not in ("regression", "classification"):
        raise ValueError("`task` must be 'regression' or 'classification'.")

    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, n_features))

    sig_idx = np.arange(n_informative, dtype=np.int64)
    col_idx = np.arange(
        n_informative, n_informative + n_redundant_collinear, dtype=np.int64
    )
    noise_idx = np.arange(
        n_informative + n_redundant_collinear, n_features, dtype=np.int64
    )

    scale = float(np.sqrt(1.0 - rho * rho))
    for k, target_col in enumerate(col_idx):
        parent = sig_idx[k % n_informative]
        X[:, target_col] = rho * X[:, parent] + scale * rng.standard_normal(n_samples)

    # Combine linear, nonlinear, and interaction signals so trees shine.
    eta = np.zeros(n_samples, dtype=np.float64)
    for idx in range(n_informative):
        xj = X[:, idx]
        mod = idx % 5
        if mod == 0:
            eta += 2.2 * xj
        elif mod == 1:
            eta += 2.0 * np.sin(np.pi * np.clip(xj, -2.5, 2.5) / 1.5)
        elif mod == 2:
            eta += 1.4 * (xj * xj - 1.0)
        elif mod == 3:
            partner = (idx + 1) % n_informative
            eta += 1.6 * xj * np.tanh(X[:, partner])
        else:
            partner = (idx - 1) % n_informative
            eta += 1.8 * (xj > 0.0).astype(np.float64) * np.sign(X[:, partner])

    if task == "regression":
        y = eta + noise_std * rng.standard_normal(n_samples)
    else:
        logits = eta / max(float(np.std(eta)), 1e-6) * 2.5
        logits += noise_std * rng.standard_normal(n_samples)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        y = (rng.random(n_samples) < probs).astype(np.int64)

    roles: list[str] = (
        ["signal"] * n_informative
        + ["collinear_proxy"] * n_redundant_collinear
        + ["noise"] * int(noise_idx.size)
    )
    meta: dict[str, Any] = {
        "signal_indices": sig_idx,
        "collinear_indices": col_idx,
        "noise_indices": noise_idx,
        "rho": float(rho),
        "task": task,
        "feature_roles": roles,
    }
    return X, y, meta
