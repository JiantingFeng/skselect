"""Run with Python -I after installing just the built wheel in an empty venv."""

from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
from sklearn.linear_model import Ridge

import skselect

assert version("skselect") == skselect.__version__
for name in (
    "xgboost",
    "lightgbm",
    "pandas",
    "polars",
    "matplotlib",
    "shap",
    "knockpy",
):
    assert find_spec(name) is None, f"Unexpected extra dependency: {name}"
X, y, _ = skselect.make_collinear_synthetic(
    n_samples=300,
    n_features=15,
    n_informative=5,
    n_redundant_collinear=5,
)
small, selector = skselect.select_features(
    X, y, random_state=42, return_selector=True, n_jobs=2
)
assert selector.backend_ == "sklearn_histgb"
np.testing.assert_array_equal(small, X[:, selector.get_support()])
assert isinstance(selector.summary(), list)
pipe = skselect.make_selection_pipeline(Ridge(), method="gain", random_state=42)
pipe.fit(X[:240], y[:240])
assert np.isfinite(pipe.predict(X[240:])).all()
print("Core installation OK", skselect.__version__, small.shape)
