"""Data container normalization, category encoding, and missing-value helpers."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, overload

import numpy as np


def _lazy_isinstance(instance: Any, module: str, name: str) -> bool:
    """Check object class identity by string without importing optional deps."""
    cls = instance.__class__
    return cls.__module__ == module and cls.__name__ == name


def _is_pandas_df(data: Any) -> bool:
    return _lazy_isinstance(data, "pandas.core.frame", "DataFrame") or _lazy_isinstance(
        data, "pandas", "DataFrame"
    )


def _is_pandas_series(data: Any) -> bool:
    return _lazy_isinstance(data, "pandas.core.series", "Series") or _lazy_isinstance(
        data, "pandas", "Series"
    )


def _is_polars_lazyframe(data: Any) -> bool:
    return _lazy_isinstance(data, "polars.lazyframe.frame", "LazyFrame")


def _is_polars_df(data: Any) -> bool:
    return _lazy_isinstance(
        data, "polars.dataframe.frame", "DataFrame"
    ) or _is_polars_lazyframe(data)


def _is_polars_series(data: Any) -> bool:
    return _lazy_isinstance(data, "polars.series.series", "Series")


def _detect_input_kind(X: Any) -> str:
    """Classify the tabular container type of ``X``."""
    if _is_pandas_df(X):
        return "pandas"
    if _is_polars_df(X):
        return "polars"
    return "numpy"


def _is_missing_scalar(value: Any) -> bool:
    """Check whether a scalar value represents a missing entry."""
    if value is None:
        return True
    if type(value).__name__ in {"NAType", "NaTType"} and type(
        value
    ).__module__.startswith("pandas."):
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    try:
        cmp_res = value != value
        return bool(cmp_res) if isinstance(cmp_res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _sort_categories(values: Sequence[Any]) -> list[Any]:
    """Return deterministically sorted unique non-missing categories."""
    unique: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for val in values:
        if _is_missing_scalar(val):
            continue
        key = (type(val).__name__, repr(val))
        if key not in seen:
            seen.add(key)
            unique.append(val)
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=lambda v: (type(v).__name__, str(v)))


def _to_1d_array(y: Any) -> np.ndarray:
    """Convert a 1D target (NumPy, Pandas, Polars) to a 1D ndarray."""
    if _is_pandas_series(y) or _is_polars_series(y):
        return np.asarray(y.to_numpy())
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"`y` must be 1-dimensional, got shape {arr.shape}.")
    return arr


@dataclass
class _ColumnImputer:
    """Pure NumPy column-wise median (numeric) / mode (categorical) imputer."""

    fill_values_: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )

    def fit(
        self,
        X: np.ndarray,
        is_categorical: np.ndarray | None = None,
    ) -> _ColumnImputer:
        n_cols = X.shape[1]
        cat_mask = (
            np.zeros(n_cols, dtype=bool)
            if is_categorical is None
            else np.asarray(is_categorical, dtype=bool)
        )
        fills = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            col = X[:, j]
            finite = col[~np.isnan(col)]
            if finite.size == 0:
                fills[j] = 0.0
            elif cat_mask[j]:
                vals, counts = np.unique(finite, return_counts=True)
                fills[j] = float(vals[int(np.argmax(counts))])
            else:
                fills[j] = float(np.median(finite))
        self.fill_values_ = fills
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.asarray(X, dtype=np.float64).copy()
        nan_mask = np.isnan(out)
        if np.any(nan_mask):
            rows, cols = np.nonzero(nan_mask)
            out[rows, cols] = self.fill_values_[cols]
        return out

    def fit_transform(
        self,
        X: np.ndarray,
        is_categorical: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.fit(X, is_categorical=is_categorical).transform(X)


@overload
def _impute_array(
    X_fit: np.ndarray,
    X_apply: None = None,
    is_categorical: np.ndarray | None = None,
) -> np.ndarray: ...


@overload
def _impute_array(
    X_fit: np.ndarray,
    X_apply: np.ndarray,
    is_categorical: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...


def _impute_array(
    X_fit: np.ndarray,
    X_apply: np.ndarray | None = None,
    is_categorical: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Impute NaN values in ``X_fit`` (and optionally ``X_apply``)."""
    imputer = _ColumnImputer().fit(X_fit, is_categorical=is_categorical)
    out_fit = imputer.transform(X_fit)
    if X_apply is None:
        return out_fit
    return out_fit, imputer.transform(X_apply)


@dataclass
class _DataAdapter:
    """Normalize NumPy, Pandas, and Polars inputs while tracking metadata."""

    feature_names_in_: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=object)
    )
    n_features_in_: int = 0
    input_kind_: str = "numpy"
    is_categorical_: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=bool)
    )
    feature_types_: list[str] | None = None
    categories_: dict[int, dict[Any, int]] = field(default_factory=dict)
    n_categories_: dict[int, int] = field(default_factory=dict)

    @staticmethod
    def _is_pandas_cat_dtype(dtype: Any) -> bool:
        pd = importlib.import_module("pandas")
        return bool(
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
        )

    @staticmethod
    def _is_polars_cat_dtype(dtype: Any) -> bool:
        pl = importlib.import_module("polars")
        string_dtypes: tuple[Any, ...] = (pl.Utf8,)
        if hasattr(pl, "String"):
            string_dtypes = (pl.Utf8, pl.String)
        if dtype == pl.Categorical or dtype in string_dtypes:
            return True
        if hasattr(pl, "Enum") and isinstance(dtype, pl.Enum):
            return True
        return False

    def fit_transform(
        self,
        X: Any,
        feature_types: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Fit column metadata / category encodings and convert to float64."""
        kind = _detect_input_kind(X)
        if kind == "polars" and _is_polars_lazyframe(X):
            X = X.collect()

        self.input_kind_ = kind
        if kind == "pandas":
            col_names = [str(c) for c in X.columns]
            n_rows, n_cols = X.shape
            auto_cat = np.array(
                [self._is_pandas_cat_dtype(dt) for dt in X.dtypes], dtype=bool
            )
            raw_cols = [X.iloc[:, j].to_numpy() for j in range(n_cols)]
        elif kind == "polars":
            col_names = [str(c) for c in X.columns]
            n_rows, n_cols = X.height, X.width
            auto_cat = np.array(
                [self._is_polars_cat_dtype(dt) for dt in X.dtypes], dtype=bool
            )
            raw_cols = [X.to_series(j).to_numpy() for j in range(n_cols)]
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(f"`X` must be 2-dimensional, got shape {arr.shape}.")
            n_rows, n_cols = arr.shape
            col_names = [f"x{j}" for j in range(n_cols)]
            auto_cat = np.array(
                [arr.dtype.kind in ("O", "U", "S")] * n_cols, dtype=bool
            )
            raw_cols = [arr[:, j] for j in range(n_cols)]

        if n_cols == 0 or n_rows == 0:
            raise ValueError("X must contain at least one row and one feature.")
        if len(set(col_names)) != n_cols:
            raise ValueError("DataFrame feature names must be unique.")
        if feature_types is not None:
            if len(feature_types) != n_cols:
                raise ValueError(
                    f"`feature_types` length ({len(feature_types)}) does not match "
                    f"number of features ({n_cols})."
                )
            if not set(feature_types) <= {"q", "c"}:
                raise ValueError("Use 'q' or 'c' for each entry in `feature_types`.")
            is_cat = np.array([ft == "c" for ft in feature_types], dtype=bool)
            ft_list = ["c" if flag else "q" for flag in is_cat]
        else:
            is_cat = auto_cat
            ft_list = ["c" if flag else "q" for flag in is_cat]

        self.feature_names_in_ = np.asarray(col_names, dtype=object)
        self.n_features_in_ = n_cols
        self.is_categorical_ = is_cat
        self.feature_types_ = (
            ft_list if (feature_types is not None or bool(np.any(is_cat))) else None
        )
        self.categories_ = {}
        self.n_categories_ = {}

        out = np.empty((n_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            col = raw_cols[j]
            if is_cat[j]:
                col_list = col.tolist()
                cats = _sort_categories(col_list)
                mapping = {cat: idx for idx, cat in enumerate(cats)}
                self.categories_[j] = mapping
                self.n_categories_[j] = max(len(cats), 1)
                encoded = np.full(n_rows, np.nan, dtype=np.float64)
                for i, val in enumerate(col_list):
                    if not _is_missing_scalar(val) and val in mapping:
                        encoded[i] = float(mapping[val])
                out[:, j] = encoded
            else:
                out[:, j] = np.asarray(col, dtype=np.float64)
        return np.ascontiguousarray(out, dtype=np.float64)

    def _align_frame(self, X: Any, kind: str) -> Any:
        """Use training order for both encoded and original DataFrame outputs."""
        if kind == "polars" and _is_polars_lazyframe(X):
            X = X.collect()
        names = [str(c) for c in X.columns]
        if len(names) != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {len(names)}."
            )
        expected = list(self.feature_names_in_)
        if self.input_kind_ == "numpy" or names == expected:
            return X
        if set(names) != set(expected):
            raise ValueError("DataFrame feature names must match those seen in fit.")
        if kind == "polars":
            return X.select(expected)
        positions = {name: i for i, name in enumerate(names)}
        return X.iloc[:, [positions[name] for name in expected]]

    def transform_X(self, X: Any) -> np.ndarray:
        """Align columns and encode ``X`` using fitted metadata."""
        kind = _detect_input_kind(X)
        if kind in ("pandas", "polars"):
            X = self._align_frame(X, kind)
        if kind == "pandas":
            n_rows = X.shape[0]
            raw_cols = [X.iloc[:, j].to_numpy() for j in range(self.n_features_in_)]
        elif kind == "polars":
            n_rows = X.height
            raw_cols = [X.to_series(j).to_numpy() for j in range(self.n_features_in_)]
        else:
            arr = np.asarray(X)
            if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"Expected 2D array with {self.n_features_in_} features, "
                    f"got shape {arr.shape}."
                )
            n_rows = arr.shape[0]
            raw_cols = [arr[:, j] for j in range(self.n_features_in_)]

        out = np.empty((n_rows, self.n_features_in_), dtype=np.float64)
        for j in range(self.n_features_in_):
            col = raw_cols[j]
            if self.is_categorical_[j]:
                mapping = self.categories_.get(j, {})
                col_list = col.tolist()
                encoded = np.full(n_rows, np.nan, dtype=np.float64)
                for i, val in enumerate(col_list):
                    if not _is_missing_scalar(val) and val in mapping:
                        encoded[i] = float(mapping[val])
                out[:, j] = encoded
            else:
                out[:, j] = np.asarray(col, dtype=np.float64)
        return np.ascontiguousarray(out, dtype=np.float64)

    def subset_output(
        self,
        X: Any,
        support: np.ndarray,
        *,
        preserve_dataframe: bool = False,
        sklearn_output: str | None = None,
    ) -> Any:
        """Select supported columns honoring container / ``set_output`` settings."""
        indices = np.flatnonzero(support)
        kind = _detect_input_kind(X)
        if kind in ("pandas", "polars") and (
            sklearn_output == kind or (preserve_dataframe and sklearn_output is None)
        ):
            X = self._align_frame(X, kind)
            if kind == "pandas":
                return X.iloc[:, indices]
            return X.select([X.columns[int(i)] for i in indices])

        arr = self.transform_X(X)
        selected = arr[:, indices]
        if sklearn_output == "pandas":
            pd = importlib.import_module("pandas")
            cols = [str(self.feature_names_in_[int(i)]) for i in indices]
            return pd.DataFrame(selected, columns=cols)
        if sklearn_output == "polars":
            pl = importlib.import_module("polars")
            cols = [str(self.feature_names_in_[int(i)]) for i in indices]
            return pl.DataFrame(selected, schema=cols)
        return selected

    def subset_feature_types(self, indices: Sequence[int]) -> list[str] | None:
        """Slice ``feature_types_`` to ``indices``."""
        if self.feature_types_ is None:
            return None
        return [self.feature_types_[int(i)] for i in indices]

    def subset_adapter(self, indices: Sequence[int]) -> _DataAdapter:
        """Build a child adapter for a subset of columns."""
        idx = [int(i) for i in indices]
        sub_ft = (
            [self.feature_types_[i] for i in idx]
            if self.feature_types_ is not None
            else None
        )
        sub_cats: dict[int, dict[Any, int]] = {}
        sub_n_cats: dict[int, int] = {}
        for new_j, old_j in enumerate(idx):
            if old_j in self.categories_:
                sub_cats[new_j] = self.categories_[old_j]
                sub_n_cats[new_j] = self.n_categories_[old_j]
        return _DataAdapter(
            feature_names_in_=self.feature_names_in_[idx].copy(),
            n_features_in_=len(idx),
            input_kind_=self.input_kind_,
            is_categorical_=self.is_categorical_[idx].copy(),
            feature_types_=sub_ft,
            categories_=sub_cats,
            n_categories_=sub_n_cats,
        )
