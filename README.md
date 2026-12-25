# skselect

Use skselect to [choose a subset of inputs](#wine), [compare accuracy with all inputs](#accuracy) or [check whether a correlated feature helps](#correlated). Each example runs independently with Python 3.12+ and the core package.

```bash
python -m pip install skselect
```

<a id="wine"></a>

## Which three measurements would you keep?

A lab wants to identify a wine's grape variety with just three tests per sample. The wine dataset bundled with scikit-learn contains 13 chemical measurements. Use the training rows to decide which three to keep.

`select_features` returns the reduced training data. Set `return_selector=True` to also get the fitted selector and apply it to new samples without using their labels.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from skselect import select_features

wine = load_wine()
train, test, y_train, _ = train_test_split(
    wine.data, wine.target, stratify=wine.target, random_state=42
)
train_small, selector = select_features(
    train, y_train, method="gain", backend="sklearn",
    max_features=3, return_selector=True, random_state=42,
)
test_small = selector.transform(test)
print(selector.get_feature_names_out(wine.feature_names).tolist())
print(train_small.shape, test_small.shape)
```

```text
['flavanoids', 'color_intensity', 'proline']
(133, 3) (45, 3)
```

Here, `gain` ranks columns by how much they improve splits in a tree ensemble. Four columns scored above the mean, so `max_features=3` kept the three highest-scoring ones. If only two had passed the cutoff, the selector would have kept two.

For NumPy arrays, pass all original columns to `transform` in training order. If the lab will collect only the three chosen measurements, fit the final classifier on `train_small` and give it those three inputs in the order shown.

<a id="accuracy"></a>

## How much accuracy do you give up?

Compare the same classifier on the same five splits, first with all 13 measurements and then with smaller limits. Start from the **full input matrix** each time. `make_selection_pipeline` learns which columns to keep inside each training fold, so the held-out labels cannot influence selection.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from skselect import make_selection_pipeline

X, y = load_wine(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def accuracy(model):
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return f"{scores.mean():.1%}"


print("All 13", accuracy(GaussianNB()))
for limit in (3, 2, 1):
    pipe = make_selection_pipeline(
        GaussianNB(), method="gain", backend="sklearn",
        max_features=limit, random_state=42,
    )
    print(f"Up to {limit}", accuracy(pipe))
```

```text
All 13 97.2%
Up to 3 95.5%
Up to 2 84.8%
Up to 1 69.7%
```

Going from 13 measurements to three cost about **1.7 percentage points** of mean accuracy in these folds. Dropping to two cost another 10.7 points. If you choose a limit from these scores, evaluate that choice on fresh data or with [nested cross-validation](quickstart.md#pipeline).

<a id="correlated"></a>

## Does a second temperature reading help?

A building manager uses an outdoor sensor to predict heating demand. Would a nearby weather station add useful information? In this simulation the station reading tracks the sensor closely, but only the sensor enters the demand equation.

```python
import numpy as np
from sklearn.linear_model import Ridge
from skselect import FeatureSelector

rng = np.random.default_rng(42)
sensor = rng.normal(10, 4, 1000)
station = sensor + rng.normal(0, 2, 1000)
demand = 50 - 2 * sensor + rng.normal(0, 3, 1000)

X = np.column_stack([sensor, station])
selector = FeatureSelector(Ridge(), method="cpi", random_state=42)
selector.fit(X, demand)
print(selector.get_feature_names_out(["sensor", "station"]).tolist())
```

```text
['sensor']
```

**Conditional permutation importance (CPI)** predicts each reading from the other one, then shuffles the unexplained part on validation rows. If the model's error rises, the reading may carry information of its own. Here only the sensor passed the cutoff. The result depends on the [conditional model and its assumptions](methods.md#cpi).

## Where to go next

| If you want to… | Try |
| --- | --- |
| Keep column names and categories when a table arrives in a different order | [pandas and Polars](quickstart.md#frames) |
| See which predictors survive across folds | [Four real datasets](real_data.md#stability) |
| Screen a wide table before a more expensive selection step | [Two-stage selection](quickstart.md#stages) |
| Understand the seven methods and their validation requirements | [Methods](methods.md) |
| Look up parameters, return values and fitted attributes | [API reference](api_reference.md) |

## Documentation

[Interactive site](https://jiantingfeng.github.io/skselect/) · [Quickstart](quickstart.md) · [Real data](real_data.md) · [Methods](methods.md) · [API](api_reference.md) · [Benchmarks](benchmarks.md) · [References](references.md) · [For agents](agents.md)
