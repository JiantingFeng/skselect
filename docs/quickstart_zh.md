# 快速上手

从首个例子开始，只需 Python 3.12+、NumPy、SciPy 和 scikit-learn。下面每段 Python 都能独立运行。分类和回归共用同一套接口。

<a id="install"></a>

## 选择安装方式

在 Python 3.12 或更高版本的环境中，从 [PyPI](https://pypi.org/project/skselect/) 安装。

```bash
python -m pip install skselect
```

要运行全部七个示例，请安装可选扩展。

```bash
python -m pip install "skselect[xgboost,lightgbm,dataframes,plotting]"
```

[GitHub Release](https://github.com/JiantingFeng/skselect/releases/latest) 另提供 wheel、源码和离线网页。下载 `skselect-docs.zip` 后解压，打开 `index.html` 即可阅读。想直接比较特征筛选效果，可看[与 XGBoost 原生增益的对照实验](gain_comparison.md)。

| 可选扩展 | 何时需要 |
| --- | --- |
| `xgboost` / `lightgbm` | 使用相应后端或原生 TreeSHAP |
| `dataframes` | 读写 pandas、Polars 表格 |
| `plotting` | 调用 `plot_importance()` |

<a id="select"></a>

## 1. 筛选并复用同一组列

`select_features` 适合先查看数据。`return_selector=True` 同时返回拟合后的选择器。验证集和未来数据只调用 `transform`。

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from skselect import select_features

X, y = load_diabetes(return_X_y=True)
train, test, y_train, y_test = train_test_split(X, y, random_state=7)
train_kept, sel = select_features(
    train, y_train, "gain", task="regression", backend="sklearn",
    random_state=7, return_selector=True
)
test_kept = sel.transform(test)
assert train_kept.shape[1] == test_kept.shape[1] == sel.n_features_selected_
print(sel.selected_features_, sel.get_support(indices=True))
```

默认 `backend="auto"` 优先使用已安装的 XGBoost，其次是 LightGBM，最后使用 scikit-learn 的直方图梯度提升模型。需要比较结果时，固定后端、随机种子和数据划分。

<a id="pipeline"></a>

## 2. 在每一折内筛选

最终模型和筛选器使用的模型可以不同。下面用岭回归的系数评估列，再做标准化和逻辑回归。传入的评估器会被克隆。

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import make_selection_pipeline

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe = make_selection_pipeline(
    model, method="gain", selector_estimator=RidgeClassifier(), random_state=7
)
auc = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc", error_score="raise")
print(auc)
grid = GridSearchCV(
    pipe,
    {"select__max_features": [5, 10], "model__logisticregression__class_weight": [None, "balanced"]},
    cv=3, scoring="roc_auc", error_score="raise",
).fit(X, y)
print(grid.best_estimator_.named_steps["select"].selected_features_)
```

参数前缀为 `select__`、`model__`。搜索后再估计泛化性能，另用测试集或外层交叉验证。流水线默认至少保留一列，这可能改变统计筛选结果。

<a id="validation"></a>

## 3. 按指定评分衡量置换影响

`permutation` 需要一份独立的验证数据。评分方向统一为越大越好。可以用 `"roc_auc"`、`"neg_log_loss"`、`"neg_root_mean_squared_error"`，或用 `make_scorer` 显式声明预测类型和损失方向。

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import train_test_split
from skselect import FeatureSelector

X, y = load_diabetes(return_X_y=True)
Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.3, random_state=11)
sel = FeatureSelector(
    Ridge(), method="permutation", n_repeats=10,
    scoring=make_scorer(mean_absolute_error, greater_is_better=False),
    random_state=11,
).fit(Xt, yt, X_val=Xv, y_val=yv)
print(sel.importances_, sel.importances_std_)
```

验证数据已经参与筛选。不要把同一份数据当作最终测试集，也不要把一份固定验证集传给所有外层折。见[评分与检验差别](methods.md#permutation)。

<a id="correlated"></a>

## 4. 比较相关特征

需要 `xgboost`。先生成 6 个信号、6 个代理和 18 个噪声列。用同一份数据比较 CPI 和 Knockoff+。在此例中，后者可能返回空集。

```python
from skselect import XGBFeatureSelector, make_collinear_synthetic

X, y, meta = make_collinear_synthetic(
    n_samples=1000, n_features=30, n_informative=6,
    n_redundant_collinear=6, rho=0.95, random_state=42,
)
for method in ("cpi", "knockoffs"):
    sel = XGBFeatureSelector(method=method, fdr=0.10, random_state=42)
    sel.fit(X[:750], y[:750], X_val=X[750:], y_val=y[750:])
    chosen = sel.get_support(indices=True)
    print(method, [(j, meta["feature_roles"][j]) for j in chosen])
```

CPI 用验证行计算损失，Knockoffs 只使用训练行。`knockoff_offset=1` 且 `fdr=0.10` 时，非空发现集至少包含 10 列。这是发现数下界，无法从中推断真实信号数。

<a id="frames"></a>

## 5. 保留列名和类别

需要 `dataframes`。拟合时记录列名和类别映射。下例打乱测试列的顺序，选择器仍按训练时的顺序返回列。Polars 的 `LazyFrame` 会先被收集为 `DataFrame`。

```python
import numpy as np
import pandas as pd
import polars as pl
from skselect import FeatureSelector

rng = np.random.default_rng(42)
x = rng.normal(size=300)
data = {"signal": x, "group": ["north", "south", "east"] * 100,
        "other": np.where(x > 1, np.nan, rng.normal(size=300))}
y = x + rng.normal(scale=0.2, size=300)
for frame in (pd.DataFrame(data), pl.DataFrame(data)):
    sel = FeatureSelector(
        method="gain", backend="sklearn", preserve_dataframe=True,
        min_features_to_select=1, random_state=42,
    ).fit(frame, y)
    out = sel.transform(frame[["other", "group", "signal"]])
    assert list(out.columns) == sel.selected_features_
    print(type(out).__name__, list(out.columns))
```

保留原表时会保留原始类别和缺失值。默认数值输出会把训练时未见类别编码为 `NaN`。内部插补用于评估模型，若下游模型不接受缺失值或原始类别，请在下游流水线中配置插补和编码。混合类型的 NumPy 数组宜显式指定 `feature_types=["q", "c", "q"]`。

<a id="stages"></a>

## 6. 用不同后端分两步筛选

需要 `xgboost` 和 `lightgbm`。先用 LightGBM 保留约 35% 的候选列，再用 XGBoost 评估其增量信息。这里将最后 300 行留给 CPI，第一步的增益排序不使用这些行。

```python
from skselect import TwoStageFeatureSelector, make_collinear_synthetic

X, y, _ = make_collinear_synthetic(n_features=100, random_state=8)
sel = TwoStageFeatureSelector(
    stage1_method="gain", stage1_backend="lightgbm", stage1_keep_ratio=0.35,
    stage2_method="cpi", stage2_backend="xgboost",
    stage2_params={"fdr": 0.10}, random_state=8,
).fit(X[:-300], y[:-300], X_val=X[-300:], y_val=y[-300:])
print(sel.stage1_support_.sum(), sel.n_features_selected_)
assert not (sel.get_support() & ~sel.stage1_support_).any()
```

若第二步是 Knockoffs 且训练行数至少为 300，默认 `sample_split="auto"` 让两步分别使用约 35% 和 65% 的训练行。它与控制候选列数量的 `stage1_keep_ratio` 是不同参数。

<a id="report"></a>

## 7. 检查结果和画图

绘图需要 `plotting`。不安装 pandas 也可以读取 `report()` 和 `summary()`。

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from skselect import FeatureSelector

X, y = load_diabetes(return_X_y=True)
sel = FeatureSelector(Ridge(), method="gain", max_features=3).fit(X, y)
print(sel.report(top_n=5))
print(sel.summary())
print("Columns changed by count constraints", (sel.raw_support_ != sel.get_support()).nonzero()[0])
ax = sel.plot_importance(top_n=8)
ax.figure.savefig("importance.png", dpi=150, bbox_inches="tight")
```

还可以下载[完整示例脚本](../examples/quickstart_demo.py)。参数定义见 [API 参考](api_reference.md)，方法选择和统计假设见[选择方法](methods.md)。
