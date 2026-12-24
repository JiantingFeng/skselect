"""Two-stage coarse-to-fine feature selection supporting cross-backend flows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from ._adapters import _DataAdapter, _to_1d_array
from ._backends import _infer_task
from .selector import (
    FeatureSelector,
    _build_summary,
    _format_report,
    _get_output_mode,
    _plot_importance,
)


class TwoStageFeatureSelector(SelectorMixin, BaseEstimator):
    """Chain a coarse filter (Stage 1) with a second selector (Stage 2).

    Supports mixing backends freely—for example, fast LightGBM ``gain`` or
    ``null_importance`` screening in Stage 1 followed by XGBoost ``knockoffs``
    or ``cpi`` in Stage 2—and plugs directly into ``sklearn.pipeline.Pipeline``.
    """

    def __init__(
        self,
        *,
        stage1_method: str | FeatureSelector = "null_importance",
        stage2_method: str | FeatureSelector = "knockoffs",
        stage1_estimator: Any | None = None,
        stage2_estimator: Any | None = None,
        stage1_backend: str = "auto",
        stage2_backend: str = "auto",
        stage1_keep_ratio: float | None = 0.3,
        min_stage1_features: int = 5,
        stage1_params: dict[str, Any] | None = None,
        stage2_params: dict[str, Any] | None = None,
        sample_split: float | str | None = "auto",
        task: str | None = None,
        enable_categorical: bool = True,
        feature_types: Sequence[str] | None = None,
        preserve_dataframe: bool = False,
        n_jobs: int = -1,
        random_state: int | None = None,
    ) -> None:
        self.stage1_method = stage1_method
        self.stage2_method = stage2_method
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.stage1_backend = stage1_backend
        self.stage2_backend = stage2_backend
        self.stage1_keep_ratio = stage1_keep_ratio
        self.min_stage1_features = min_stage1_features
        self.stage1_params = stage1_params
        self.stage2_params = stage2_params
        self.sample_split = sample_split
        self.task = task
        self.enable_categorical = enable_categorical
        self.feature_types = feature_types
        self.preserve_dataframe = preserve_dataframe
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _build_stage1(self, resolved_task: str) -> FeatureSelector:
        if isinstance(self.stage1_method, FeatureSelector):
            return clone(self.stage1_method)
        params = {} if self.stage1_params is None else dict(self.stage1_params)
        params.setdefault("n_jobs", self.n_jobs)
        params.setdefault("random_state", self.random_state)
        params.setdefault("enable_categorical", self.enable_categorical)
        return FeatureSelector(
            estimator=self.stage1_estimator,
            method=self.stage1_method,
            backend=self.stage1_backend,
            task=resolved_task,
            **params,
        )

    def _build_stage2(self, resolved_task: str) -> FeatureSelector:
        if isinstance(self.stage2_method, FeatureSelector):
            return clone(self.stage2_method)
        params = {} if self.stage2_params is None else dict(self.stage2_params)
        params.setdefault("n_jobs", self.n_jobs)
        params.setdefault(
            "random_state",
            None if self.random_state is None else self.random_state + 17,
        )
        params.setdefault("enable_categorical", self.enable_categorical)
        return FeatureSelector(
            estimator=self.stage2_estimator,
            method=self.stage2_method,
            backend=self.stage2_backend,
            task=resolved_task,
            **params,
        )

    def fit(
        self,
        X: Any,
        y: Any,
        X_val: Any | None = None,
        y_val: Any | None = None,
        **fit_params: Any,
    ) -> TwoStageFeatureSelector:
        """Run Stage 1 screening followed by Stage 2 statistical selection."""
        if (X_val is None) != (y_val is None):
            raise ValueError(
                "`X_val` and `y_val` must either both be provided or both be None."
            )
        if isinstance(self.sample_split, str):
            if self.sample_split != "auto":
                raise ValueError(
                    "`sample_split` must be 'auto', None, or a float in (0, 1); "
                    f"got {self.sample_split!r}."
                )
        elif self.sample_split is not None and not 0.0 < self.sample_split < 1.0:
            raise ValueError("`sample_split` must be in (0, 1) when provided.")
        if (
            self.stage1_keep_ratio is not None
            and not 0.0 < self.stage1_keep_ratio <= 1.0
        ):
            raise ValueError("`stage1_keep_ratio` must be in (0, 1] when provided.")
        if self.min_stage1_features < 1:
            raise ValueError("`min_stage1_features` must be at least 1.")

        adapter = _DataAdapter()
        X_arr = adapter.fit_transform(X, feature_types=self.feature_types)
        y_raw = _to_1d_array(y)
        X_val_arr = None if X_val is None else adapter.transform_X(X_val)
        y_val_raw = None if y_val is None else _to_1d_array(y_val)

        ref_est = (
            self.stage1_estimator
            if self.stage1_estimator is not None
            else self.stage2_estimator
        )
        resolved_task = _infer_task(y_raw, ref_est, self.task)
        is_clf = resolved_task == "classification"

        stage2_name = (
            self.stage2_method.method
            if isinstance(self.stage2_method, FeatureSelector)
            else self.stage2_method
        )
        effective_split: float | None
        if isinstance(self.sample_split, str):
            effective_split = (
                0.35 if (stage2_name == "knockoffs" and X_arr.shape[0] >= 300) else None
            )
        else:
            effective_split = self.sample_split

        params1, params2 = fit_params.copy(), fit_params.copy()
        if effective_split is not None:
            stratify: np.ndarray | None = None
            if is_clf:
                _, counts = np.unique(y_raw, return_counts=True)
                if np.all(counts >= 2):
                    stratify = y_raw
            first, second = train_test_split(
                np.arange(len(y_raw)),
                train_size=effective_split,
                random_state=self.random_state,
                stratify=stratify,
            )
            X_s1, X_s2 = X_arr[first], X_arr[second]
            y_s1, y_s2 = y_raw[first], y_raw[second]
            if fit_params.get("sample_weight") is not None:
                weights = np.asarray(fit_params["sample_weight"])
                params1["sample_weight"] = weights[first]
                params2["sample_weight"] = weights[second]
        else:
            X_s1, y_s1 = X_arr, y_raw
            X_s2, y_s2 = X_arr, y_raw

        stage1 = self._build_stage1(resolved_task)
        stage1.set_params(feature_types=adapter.feature_types_)
        stage1.fit(X_s1, y_s1, X_val=X_val_arr, y_val=y_val_raw, **params1)

        n_features = adapter.n_features_in_
        if self.stage1_keep_ratio is not None:
            k_keep = max(
                min(self.min_stage1_features, n_features),
                int(round(self.stage1_keep_ratio * n_features)),
            )
            k_keep = min(k_keep, n_features)
            top_idx = np.argsort(stage1.importances_)[::-1][:k_keep]
            stage1_support = np.zeros(n_features, dtype=bool)
            stage1_support[top_idx] = True
        else:
            stage1_support = np.asarray(stage1.support_, dtype=bool).copy()
            min_keep = min(self.min_stage1_features, n_features)
            if int(np.sum(stage1_support)) < min_keep:
                top_idx = np.argsort(stage1.importances_)[::-1][:min_keep]
                stage1_support[top_idx] = True

        s1_indices = np.flatnonzero(stage1_support)
        sub_ft = adapter.subset_feature_types(s1_indices.tolist())

        stage2 = self._build_stage2(resolved_task)
        stage2.set_params(feature_types=sub_ft)
        X_s2_sub = X_s2[:, s1_indices]
        X_val_sub = None if X_val_arr is None else X_val_arr[:, s1_indices]
        stage2.fit(X_s2_sub, y_s2, X_val=X_val_sub, y_val=y_val_raw, **params2)

        support = np.zeros(n_features, dtype=bool)
        support[s1_indices[stage2.support_]] = True

        importances = np.zeros(n_features, dtype=np.float64)
        importances[s1_indices] = stage2.importances_
        importances_std: np.ndarray | None = None
        if stage2.importances_std_ is not None:
            importances_std = np.full(n_features, np.nan, dtype=np.float64)
            importances_std[s1_indices] = stage2.importances_std_

        p_values: np.ndarray | None = None
        if stage2.p_values_ is not None:
            p_values = np.ones(n_features, dtype=np.float64)
            p_values[s1_indices] = stage2.p_values_

        p_values_adj: np.ndarray | None = None
        if stage2.p_values_adj_ is not None:
            p_values_adj = np.ones(n_features, dtype=np.float64)
            p_values_adj[s1_indices] = stage2.p_values_adj_

        boruta_status: np.ndarray | None = None
        if stage2.boruta_status_ is not None:
            boruta_status = np.full(n_features, "FilteredStage1", dtype=object)
            boruta_status[s1_indices] = stage2.boruta_status_

        self.adapter_ = adapter
        self.task_ = resolved_task
        self.stage1_ = stage1
        self.stage2_ = stage2
        self.stage1_support_ = stage1_support
        self.raw_support_ = np.zeros(n_features, dtype=bool)
        self.raw_support_[s1_indices] = stage2.raw_support_
        self.effective_method_ = (
            f"{stage1.effective_method_}->{stage2.effective_method_}"
        )
        self.feature_names_in_ = adapter.feature_names_in_
        self.n_features_in_ = n_features
        self.support_ = support
        self.importances_ = importances
        self.importances_std_ = importances_std
        self.p_values_ = p_values
        self.p_values_adj_ = p_values_adj
        self.boruta_status_ = boruta_status
        return self

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_")
        return np.asarray(self.support_, dtype=bool)

    def transform(self, X: Any) -> Any:
        """Reduce ``X`` to the Stage 2 selected features."""
        check_is_fitted(self, "support_")
        return self.adapter_.subset_output(
            X,
            self.support_,
            preserve_dataframe=self.preserve_dataframe,
            sklearn_output=_get_output_mode(self),
        )

    def fit_transform(
        self,
        X: Any,
        y: Any | None = None,
        X_val: Any | None = None,
        y_val: Any | None = None,
        **fit_params: Any,
    ) -> Any:
        """Fit both stages and transform ``X``."""
        return self.fit(X, y, X_val=X_val, y_val=y_val, **fit_params).transform(X)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        """Return selected output feature names."""
        check_is_fitted(self, "support_")
        names = (
            self.feature_names_in_
            if input_features is None
            else np.asarray(list(input_features), dtype=object)
        )
        return np.asarray(names[self.support_], dtype=object)

    @property
    def selected_features_(self) -> list[str]:
        """List of names of selected features."""
        check_is_fitted(self, "support_")
        return [str(name) for name in self.feature_names_in_[self.support_]]

    @property
    def dropped_features_(self) -> list[str]:
        """List of names of dropped features."""
        check_is_fitted(self, "support_")
        return [str(name) for name in self.feature_names_in_[~self.support_]]

    @property
    def n_features_selected_(self) -> int:
        """Number of selected features."""
        check_is_fitted(self, "support_")
        return int(np.sum(self.support_))

    def summary(self) -> Any:
        """Return a summary table spanning all original features."""
        check_is_fitted(self, "support_")
        return _build_summary(
            self.feature_names_in_,
            self.support_,
            self.importances_,
            self.importances_std_,
            self.p_values_,
            self.p_values_adj_,
            None,
            self.boruta_status_,
        )

    def report(self, top_n: int | None = 20) -> str:
        """Return a readable plain-text table summarizing both stages."""
        check_is_fitted(self, "support_")
        s1_label = (
            self.stage1_.effective_method_
            if hasattr(self.stage1_, "effective_method_")
            else str(self.stage1_method)
        )
        s2_label = (
            self.stage2_.effective_method_
            if hasattr(self.stage2_, "effective_method_")
            else str(self.stage2_method)
        )
        return _format_report(
            title=self.__class__.__name__,
            method=f"{s1_label}->{s2_label}",
            backend=f"{self.stage1_.backend_}->{self.stage2_.backend_}",
            task=self.task_,
            feature_names=self.feature_names_in_,
            support=self.support_,
            importances=self.importances_,
            importances_std=self.importances_std_,
            p_values_adj=self.p_values_adj_,
            boruta_status=self.boruta_status_,
            top_n=top_n,
        )

    def plot_importance(
        self,
        top_n: int = 20,
        ax: Any | None = None,
        title: str | None = None,
    ) -> Any:
        """Plot a horizontal bar chart of Stage 2 feature importances."""
        check_is_fitted(self, "support_")
        return _plot_importance(
            feature_names=self.feature_names_in_,
            support=self.support_,
            importances=self.importances_,
            importances_std=self.importances_std_,
            threshold=getattr(self.stage2_, "knockoff_threshold_", None),
            top_n=top_n,
            ax=ax,
            title=title,
        )
