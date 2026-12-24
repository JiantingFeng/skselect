"""Collision-free parallel execution and deterministic RNG helpers."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits


def _resolve_n_jobs(n_jobs: int) -> int:
    """Translate scikit-learn style ``n_jobs`` to a positive worker count."""
    if n_jobs == 0:
        raise ValueError("`n_jobs` cannot be 0.")
    if n_jobs < 0:
        cpu = os.cpu_count() or 1
        return max(1, cpu + 1 + n_jobs)
    return int(n_jobs)


def _parallel_execute[T, R](
    worker_fn: Callable[[T], R],
    items: Sequence[T],
    *,
    n_jobs: int = -1,
    prefer: str = "threads",
) -> list[R]:
    """Run independent tasks in parallel without oversubscribing inner threads."""
    if len(items) == 0:
        return []
    workers = _resolve_n_jobs(n_jobs)
    if workers == 1 or len(items) == 1:
        return [worker_fn(item) for item in items]
    if prefer == "threads":

        def _run_limited(item: T) -> R:
            with threadpool_limits(limits=1):
                return worker_fn(item)

        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            return list(pool.map(_run_limited, items))
    return list(
        Parallel(n_jobs=workers, prefer=prefer)(delayed(worker_fn)(it) for it in items)
    )


def _spawn_rngs(random_state: int | None, count: int) -> list[np.random.Generator]:
    """Spawn ``count`` independent deterministic NumPy RNG streams."""
    ss = np.random.SeedSequence(random_state)
    return [np.random.default_rng(child) for child in ss.spawn(count)]


def _adjust_pvalues(p_values: np.ndarray, method: str = "bh") -> np.ndarray:
    """Adjust p-values using BH FDR, Bonferroni, or no correction."""
    from scipy import stats

    p = np.clip(np.asarray(p_values, dtype=np.float64), 0.0, 1.0)
    if p.size == 0 or method == "none":
        return p.copy()
    if method == "bonferroni":
        return np.minimum(1.0, p * float(p.size))
    if method == "bh":
        return np.asarray(
            stats.false_discovery_control(p, method="bh"), dtype=np.float64
        )
    raise ValueError(
        f"`p_adjust` must be 'bh', 'bonferroni', or 'none'; got {method!r}."
    )
