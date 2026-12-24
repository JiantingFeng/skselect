"""Self-contained feature selection for scikit-learn, XGBoost, and LightGBM.

All statistical algorithms—native TreeSHAP aggregation, validation permutation
importance, null importance, recursive feature elimination, Boruta-SHAP,
second-order Gaussian knockoffs (pure-NumPy Adaptive Lasso generalized
correlation thresholding with MVR/SDP/equi solvers), and conditional
permutation importance (thin-SVD vectorized GCV Ridge and shallow tree
conditional models)—are implemented in-house using only NumPy, SciPy, and
scikit-learn.
"""

from .convenience import make_selection_pipeline, select_features
from .pipeline import TwoStageFeatureSelector
from .selector import FeatureSelector, LGBMFeatureSelector, XGBFeatureSelector
from .synthetic import make_collinear_synthetic

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "select_features",
    "make_selection_pipeline",
    "FeatureSelector",
    "XGBFeatureSelector",
    "LGBMFeatureSelector",
    "TwoStageFeatureSelector",
    "make_collinear_synthetic",
]
