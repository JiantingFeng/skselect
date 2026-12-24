"""Unified estimator adapters for XGBoost, LightGBM, and scikit-learn."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import type_of_target

from ._adapters import _ColumnImputer


def _module_is_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _detect_backend(estimator: Any) -> str:
    """Identify estimator backend: xgboost, lightgbm, sklearn_histgb, or sklearn."""
    module = estimator.__class__.__module__
    cls_name = estimator.__class__.__name__
    if module.startswith("xgboost") or hasattr(estimator, "get_booster"):
        return "xgboost"
    if module.startswith("lightgbm"):
        return "lightgbm"
    if "HistGradientBoosting" in cls_name and module.startswith("sklearn"):
        return "sklearn_histgb"
    return "sklearn"


def _infer_task(
    y: np.ndarray,
    estimator: Any | None,
    task: str | None,
) -> str:
    """Resolve task as ``'classification'`` or ``'regression'``."""
    if task is not None:
        if task not in ("classification", "regression"):
            raise ValueError(
                f"`task` must be 'classification', 'regression', or None; got {task!r}."
            )
        return task
    if estimator is not None:
        if isinstance(estimator, ClassifierMixin) or (
            getattr(estimator, "_estimator_type", None) == "classifier"
        ):
            return "classification"
        if isinstance(estimator, RegressorMixin) or (
            getattr(estimator, "_estimator_type", None) == "regressor"
        ):
            return "regression"
        name = estimator.__class__.__name__.lower()
        if "classifier" in name:
            return "classification"
        if "regressor" in name:
            return "regression"

    y_type = type_of_target(y)
    if y_type in ("binary", "multiclass"):
        return "classification"
    if y_type in ("continuous", "continuous-multioutput"):
        return "regression"
    raise ValueError(
        f"Unable to infer task from target type {y_type!r}. "
        "Pass `task='classification'` or `task='regression'` explicitly."
    )


def _encode_target(
    y: np.ndarray,
    y_val: np.ndarray | None,
    is_classification: bool,
) -> tuple[np.ndarray, np.ndarray | None, LabelEncoder | None]:
    """Encode classification labels to ``0..C-1`` or cast regression targets."""
    if not is_classification:
        return (
            np.asarray(y, dtype=np.float64),
            None if y_val is None else np.asarray(y_val, dtype=np.float64),
            None,
        )
    encoder = LabelEncoder()
    y_enc = np.asarray(encoder.fit_transform(y), dtype=np.int64)
    if y_val is None:
        return y_enc, None, encoder
    return y_enc, np.asarray(encoder.transform(y_val), dtype=np.int64), encoder


def _build_default_estimator(
    backend: str,
    is_classification: bool,
    *,
    random_state: int | None = None,
    n_jobs: int = 1,
) -> Any:
    """Create a well-regularized default estimator for the chosen backend."""
    resolved = backend
    if resolved == "auto":
        if _module_is_available("xgboost"):
            resolved = "xgboost"
        elif _module_is_available("lightgbm"):
            resolved = "lightgbm"
        else:
            resolved = "sklearn"

    if resolved == "xgboost":
        xgb = importlib.import_module("xgboost")
        cls = xgb.XGBClassifier if is_classification else xgb.XGBRegressor
        return cls(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bynode=0.7,
            tree_method="hist",
            verbosity=0,
            random_state=random_state,
            n_jobs=n_jobs,
        )
    if resolved == "lightgbm":
        lgb = importlib.import_module("lightgbm")
        cls = lgb.LGBMClassifier if is_classification else lgb.LGBMRegressor
        return cls(
            n_estimators=150,
            num_leaves=15,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            verbose=-1,
            random_state=random_state,
            n_jobs=n_jobs,
        )
    if resolved in ("sklearn", "sklearn_histgb"):
        cls = (
            HistGradientBoostingClassifier
            if is_classification
            else HistGradientBoostingRegressor
        )
        return cls(
            max_iter=150,
            max_depth=5,
            learning_rate=0.08,
            random_state=random_state,
        )
    raise ValueError(
        f"Unknown `backend`={backend!r}. Expected 'auto', 'xgboost', "
        "'lightgbm', or 'sklearn'."
    )


def _prepare_estimator(
    estimator: Any | None,
    backend: str,
    is_classification: bool,
    *,
    random_state: int | None = None,
    n_jobs: int | None = None,
) -> tuple[Any, str]:
    """Clone user estimator or build a default backend estimator."""
    if estimator is None:
        est = _build_default_estimator(
            backend,
            is_classification,
            random_state=random_state,
            n_jobs=1 if n_jobs is None else n_jobs,
        )
        return est, _detect_backend(est)

    est = clone(estimator)
    params = est.get_params(deep=False)
    updates: dict[str, Any] = {}
    if (
        random_state is not None
        and "random_state" in params
        and params["random_state"] is None
    ):
        updates["random_state"] = random_state
    if n_jobs is not None:
        if "n_jobs" in params:
            updates["n_jobs"] = n_jobs
        if "nthread" in params:
            updates["nthread"] = n_jobs
        if "num_threads" in params:
            updates["num_threads"] = n_jobs
    if updates:
        est.set_params(**updates)
    return est, _detect_backend(est)


def _lock_single_thread(estimator: Any) -> Any:
    """Clone ``estimator`` and enforce single-threaded inner execution."""
    est = clone(estimator)
    params = est.get_params(deep=False)
    updates: dict[str, Any] = {}
    for key in ("n_jobs", "nthread", "num_threads"):
        if key in params:
            updates[key] = 1
    if updates:
        est.set_params(**updates)
    return est


def _lock_fitted_single_thread(fitted_model: Any) -> None:
    """Force single-threaded inference on an already-fitted model."""
    target = (
        fitted_model.estimator_
        if isinstance(fitted_model, _ImputedEstimatorWrapper)
        else fitted_model
    )
    if hasattr(target, "set_params"):
        params = target.get_params(deep=False)
        updates = {k: 1 for k in ("n_jobs", "nthread", "num_threads") if k in params}
        if updates:
            target.set_params(**updates)
    backend = _detect_backend(target)
    if backend == "xgboost" and hasattr(target, "get_booster"):
        target.get_booster().set_param({"nthread": 1})
    elif backend == "lightgbm" and hasattr(target, "booster_"):
        target.booster_.params["num_threads"] = 1


def _set_rng_seed(estimator: Any, rng: np.random.Generator) -> None:
    """Assign a deterministic integer seed drawn from ``rng``."""
    if "random_state" in estimator.get_params(deep=False):
        estimator.set_params(random_state=int(rng.integers(0, 2**31 - 1)))


def _get_best_iteration(fitted_model: Any) -> int | None:
    """Safely retrieve ``best_iteration`` across XGBoost and LightGBM."""
    for attr in ("best_iteration", "best_iteration_"):
        try:
            val = getattr(fitted_model, attr)
        except AttributeError:
            val = None
        if val is not None:
            return int(val)
    return None


def _get_thread_params(estimator: Any) -> dict[str, Any]:
    """Capture thread-related hyperparameters from an estimator."""
    params = estimator.get_params(deep=False)
    return {k: params[k] for k in ("n_jobs", "nthread", "num_threads") if k in params}


def _configure_categoricals(
    est: Any,
    backend: str,
    feature_types: Sequence[str] | None,
    *,
    enable_categorical: bool,
) -> tuple[list[int] | None, np.ndarray | None]:
    """Configure backend-native categorical handling and return indices/mask."""
    if feature_types is None or not enable_categorical:
        params = est.get_params(deep=False)
        if backend == "xgboost" and params.get("feature_types") is not None:
            est.set_params(feature_types=None)
        if (
            backend == "sklearn_histgb"
            and params.get("categorical_features") is not None
        ):
            est.set_params(categorical_features=None)
        return None, None

    cat_mask = np.array([ft == "c" for ft in feature_types], dtype=bool)
    cat_indices = [int(i) for i in np.flatnonzero(cat_mask)]
    if not cat_indices:
        return None, None

    if backend == "xgboost":
        params = est.get_params(deep=False)
        updates: dict[str, Any] = {}
        if "enable_categorical" in params:
            updates["enable_categorical"] = True
        if "feature_types" in params:
            updates["feature_types"] = list(feature_types)
        if updates:
            est.set_params(**updates)
    elif backend == "sklearn_histgb":
        est.set_params(categorical_features=cat_mask)
    return cat_indices, cat_mask


class _ImputedEstimatorWrapper:
    """Wrap generic sklearn estimators that do not natively accept NaN."""

    def __init__(self, estimator: Any, imputer: _ColumnImputer) -> None:
        self.estimator_ = estimator
        self.imputer_ = imputer
        self._estimator_type = getattr(estimator, "_estimator_type", None)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator_.predict(self.imputer_.transform(X)))

    def __sklearn_tags__(self) -> Any:
        return get_tags(self.estimator_)

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.estimator_.classes_)

    @available_if(lambda self: hasattr(self.estimator_, "predict_proba"))
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator_.predict_proba(self.imputer_.transform(X)))

    @available_if(lambda self: hasattr(self.estimator_, "decision_function"))
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator_.decision_function(self.imputer_.transform(X)))

    def get_params(self, deep: bool = False) -> dict[str, Any]:
        return dict(self.estimator_.get_params(deep=deep))

    def set_params(self, **params: Any) -> _ImputedEstimatorWrapper:
        self.estimator_.set_params(**params)
        return self


def _fit_backend_estimator(
    base_estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
    single_thread: bool = False,
    rng: np.random.Generator | None = None,
    eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    early_stopping_rounds: int | None = None,
    fit_params: dict[str, Any] | None = None,
) -> Any:
    """Clone and fit an estimator with backend-aware NaN/cat/early-stopping."""
    est = (
        _lock_single_thread(base_estimator) if single_thread else clone(base_estimator)
    )
    if rng is not None:
        _set_rng_seed(est, rng)

    backend = _detect_backend(est)
    cat_indices, cat_mask = _configure_categoricals(
        est, backend, feature_types, enable_categorical=enable_categorical
    )
    kwargs = {} if fit_params is None else dict(fit_params)

    has_nan = bool(np.isnan(X).any())
    if eval_set is not None:
        has_nan = has_nan or bool(np.isnan(eval_set[0]).any())

    if backend == "xgboost":
        if early_stopping_rounds is not None and eval_set is not None:
            est.set_params(early_stopping_rounds=int(early_stopping_rounds))
            kwargs["eval_set"] = [eval_set]
            kwargs.setdefault("verbose", False)
        est.fit(X, y, **kwargs)
        return est

    if backend == "lightgbm":
        if cat_indices is not None:
            kwargs["categorical_feature"] = cat_indices
        if early_stopping_rounds is not None and eval_set is not None:
            lgb = importlib.import_module("lightgbm")
            fit_sig = inspect.signature(est.fit).parameters
            if "eval_X" in fit_sig and "eval_y" in fit_sig:
                kwargs["eval_X"] = eval_set[0]
                kwargs["eval_y"] = eval_set[1]
            else:
                kwargs["eval_set"] = [eval_set]
            callbacks = list(kwargs.get("callbacks", []))
            callbacks.append(
                lgb.early_stopping(int(early_stopping_rounds), verbose=False)
            )
            callbacks.append(lgb.log_evaluation(0))
            kwargs["callbacks"] = callbacks
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*feature names.*")
            warnings.filterwarnings(
                "ignore", message=".*categorical_feature in Dataset.*"
            )
            est.fit(X, y, **kwargs)
        return est

    if backend == "sklearn_histgb":
        if early_stopping_rounds is not None:
            est.set_params(
                early_stopping=True,
                n_iter_no_change=int(early_stopping_rounds),
            )
            if (
                eval_set is not None
                and "X_val" in inspect.signature(est.fit).parameters
            ):
                kwargs["X_val"], kwargs["y_val"] = eval_set
        est.fit(X, y, **kwargs)
        return est

    # Generic scikit-learn estimator: auto-impute when NaNs are present.
    if has_nan:
        imputer = _ColumnImputer().fit(X, is_categorical=cat_mask)
        est.fit(imputer.transform(X), y, **kwargs)
        return _ImputedEstimatorWrapper(est, imputer)
    est.fit(X, y, **kwargs)
    return est


def _predict_safe(fitted_model: Any, X: np.ndarray) -> np.ndarray:
    """Predict while silencing LightGBM feature-name mismatch warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*feature names.*")
        return np.asarray(fitted_model.predict(X))


def _predict_proba_safe(fitted_model: Any, X: np.ndarray) -> np.ndarray:
    """Predict probabilities while silencing LightGBM feature-name warnings."""
    if not hasattr(fitted_model, "predict_proba"):
        raise ValueError("This classification loss requires predict_proba().")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*feature names.*")
        return np.asarray(fitted_model.predict_proba(X), dtype=np.float64)


def _extract_xgboost_shap(
    model: Any,
    X: np.ndarray,
    *,
    feature_types: Sequence[str] | None,
    enable_categorical: bool,
) -> np.ndarray:
    """Zero-dependency native TreeSHAP extraction for XGBoost."""
    xgb = importlib.import_module("xgboost")
    booster = model.get_booster()
    missing = getattr(model, "missing", np.nan)
    nthread = getattr(model, "n_jobs", 1) or 1
    ft = (
        list(feature_types)
        if (feature_types is not None and enable_categorical)
        else None
    )
    dmat = xgb.DMatrix(
        X,
        missing=missing,
        nthread=int(max(1, nthread)),
        feature_types=ft,
        enable_categorical=bool(ft is not None),
    )
    best_iter = _get_best_iteration(model)
    it_range = (0, best_iter + 1) if best_iter is not None else (0, 0)
    contribs = np.asarray(
        booster.predict(
            dmat,
            pred_contribs=True,
            iteration_range=it_range,
            validate_features=False,
        ),
        dtype=np.float64,
    )
    if contribs.ndim == 2:
        return np.mean(np.abs(contribs[:, :-1]), axis=0)
    if contribs.ndim == 3:
        return np.mean(np.abs(contribs[:, :, :-1]), axis=(0, 1))
    raise ValueError(f"Unexpected XGBoost `pred_contribs` shape: {contribs.shape}.")


def _extract_xgboost_gain(model: Any, n_features: int) -> np.ndarray:
    """Extract dense total-gain importance vector from XGBoost booster.

    Uses ``total_gain`` rather than per-split average ``gain`` so nonlinear
    features requiring multiple splits are not penalized and scores align with
    LightGBM and scikit-learn HistGradientBoosting gain definitions.
    """
    booster = model.get_booster()
    scores = booster.get_score(importance_type="total_gain")
    out = np.zeros(n_features, dtype=np.float64)
    if not scores:
        return out
    feat_names = booster.feature_names
    name_map = (
        {name: idx for idx, name in enumerate(feat_names)}
        if feat_names is not None
        else {}
    )
    for key, val in scores.items():
        idx: int | None = None
        if key in name_map:
            idx = name_map[key]
        elif key.startswith("f") and key[1:].isdigit():
            parsed = int(key[1:])
            if 0 <= parsed < n_features:
                idx = parsed
        if idx is not None:
            out[idx] = float(val)
    return out


def _extract_lightgbm_shap(model: Any, X: np.ndarray) -> np.ndarray:
    """Zero-dependency native TreeSHAP extraction for LightGBM."""
    n_samples, n_features = X.shape
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*feature names.*")
        raw = model.predict(X, pred_contrib=True)

    if isinstance(raw, list):
        arrays = [
            np.asarray(
                part.toarray() if sparse.issparse(part) else part, dtype=np.float64
            )
            for part in raw
        ]
        stacked = np.stack(arrays, axis=1)
        return np.mean(np.abs(stacked[:, :, :-1]), axis=(0, 1))

    arr = np.asarray(raw.toarray() if sparse.issparse(raw) else raw, dtype=np.float64)
    if arr.ndim == 3:
        return np.mean(np.abs(arr[:, :, :-1]), axis=(0, 1))
    if arr.ndim == 2:
        if arr.shape[1] == n_features + 1:
            return np.mean(np.abs(arr[:, :-1]), axis=0)
        if arr.shape[1] % (n_features + 1) == 0:
            n_classes = arr.shape[1] // (n_features + 1)
            reshaped = arr.reshape(n_samples, n_classes, n_features + 1)
            return np.mean(np.abs(reshaped[:, :, :-1]), axis=(0, 1))
    raise ValueError(f"Unexpected LightGBM `pred_contrib` shape: {arr.shape}.")


def _extract_histgb_gain(model: Any, n_features: int) -> np.ndarray:
    """Extract exact total split gains directly from sklearn HistGB predictors."""
    out = np.zeros(n_features, dtype=np.float64)
    predictors = getattr(model, "_predictors", None)
    if predictors is None:
        return out
    for stage_trees in predictors:
        for tree in stage_trees:
            nodes = tree.nodes
            non_leaf = nodes["is_leaf"] == 0
            if np.any(non_leaf):
                np.add.at(out, nodes["feature_idx"][non_leaf], nodes["gain"][non_leaf])
    # HistGB encodes categorical columns first, before the numerical columns.
    # Node indices refer to that layout, not the caller's original column order.
    cat = getattr(model, "is_categorical_", None)
    if cat is not None and getattr(model, "_preprocessor", None) is not None:
        original = np.r_[np.flatnonzero(cat), np.flatnonzero(~cat)]
        out = out[np.argsort(original)]
    return np.maximum(out, 0.0)


def _extract_importance(
    fitted_model: Any,
    X: np.ndarray,
    importance_type: str,
    *,
    feature_types: Sequence[str] | None = None,
    enable_categorical: bool = True,
) -> np.ndarray:
    """Extract feature importance vector across XGBoost, LightGBM, and sklearn."""
    if importance_type not in ("shap", "gain"):
        raise ValueError(
            f"`importance_type` must be 'shap' or 'gain'; got {importance_type!r}."
        )
    if isinstance(fitted_model, _ImputedEstimatorWrapper):
        X_eval = fitted_model.imputer_.transform(X)
        model = fitted_model.estimator_
    else:
        X_eval = X
        model = fitted_model

    n_features = X_eval.shape[1]
    backend = _detect_backend(model)

    if backend == "xgboost":
        if importance_type == "shap":
            return _extract_xgboost_shap(
                model,
                X_eval,
                feature_types=feature_types,
                enable_categorical=enable_categorical,
            )
        return _extract_xgboost_gain(model, n_features)

    if backend == "lightgbm":
        if importance_type == "shap":
            return _extract_lightgbm_shap(model, X_eval)
        return np.asarray(
            model.booster_.feature_importance(importance_type="gain"),
            dtype=np.float64,
        )

    if backend == "sklearn_histgb":
        return _extract_histgb_gain(model, n_features)

    # Generic scikit-learn estimators.
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=np.float64)
    if hasattr(model, "coef_"):
        coef = np.abs(np.asarray(model.coef_, dtype=np.float64))
        if coef.ndim == 2:
            coef = np.mean(coef, axis=0)
        scales = np.nanstd(X_eval, axis=0)
        scales = np.where(scales > 1e-12, scales, 1.0)
        return coef * scales

    # Fallback: quick internal prediction-sensitivity permutation importance.
    base = _predict_safe(model, X_eval).astype(np.float64)
    rng = np.random.default_rng(0)
    scores = np.zeros(n_features, dtype=np.float64)
    for j in range(n_features):
        x_buf = X_eval.copy()
        diff = 0.0
        for _ in range(3):
            x_buf[:, j] = X_eval[rng.permutation(X_eval.shape[0]), j]
            perm = _predict_safe(model, x_buf).astype(np.float64)
            diff += float(np.mean(np.abs(base - perm)))
        scores[j] = diff / 3.0
    return scores


def _build_shallow_conditional_model(
    backend: str,
    is_classification: bool,
    *,
    random_state: int | None = None,
) -> Any:
    """Build a fast, shallow single-threaded tree model for CPI / NaN fallback."""
    resolved = backend
    if resolved == "auto":
        if _module_is_available("xgboost"):
            resolved = "xgboost"
        elif _module_is_available("lightgbm"):
            resolved = "lightgbm"
        else:
            resolved = "sklearn"

    if resolved == "xgboost":
        xgb = importlib.import_module("xgboost")
        cls = xgb.XGBClassifier if is_classification else xgb.XGBRegressor
        return cls(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            tree_method="hist",
            verbosity=0,
            random_state=random_state,
            n_jobs=1,
        )
    if resolved == "lightgbm":
        lgb = importlib.import_module("lightgbm")
        cls = lgb.LGBMClassifier if is_classification else lgb.LGBMRegressor
        return cls(
            n_estimators=50,
            num_leaves=8,
            max_depth=3,
            learning_rate=0.1,
            verbose=-1,
            random_state=random_state,
            n_jobs=1,
        )
    cls = (
        HistGradientBoostingClassifier
        if is_classification
        else HistGradientBoostingRegressor
    )
    return cls(
        max_iter=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=random_state,
    )
