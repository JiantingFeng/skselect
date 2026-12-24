"""Feature selection for scikit-learn, XGBoost and LightGBM.

Use ``select_features`` to explore one training set or
``make_selection_pipeline`` to fit selection inside cross-validation.
The package implements its own Gaussian knockoff sampler and conditional
permutation tests. XGBoost and LightGBM supply native TreeSHAP contributions.
"""

from .convenience import make_selection_pipeline, select_features
from .pipeline import TwoStageFeatureSelector
from .selector import FeatureSelector, LGBMFeatureSelector, XGBFeatureSelector
from .synthetic import make_collinear_synthetic

__version__ = "0.1.1"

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
