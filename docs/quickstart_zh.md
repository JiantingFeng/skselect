# 快速上手

如果已经划分了训练集和测试集，可以先看[如何复用筛选结果](#select)。如果还没决定保留多少列，可以[在交叉验证中调参](#pipeline)。想知道模型有多依赖某一列，可以[在验证集上打乱这一列，观察误差变化](#validation)。

每个示例都能独立运行，前三个只需要基础安装。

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

[GitHub Release](https://github.com/JiantingFeng/skselect/releases/latest) 另提供 wheel、源码和离线文档。下载 `skselect-docs.zip` 后解压，打开 `index.html` 即可阅读。

| 可选扩展 | 何时需要 |
| --- | --- |
| `xgboost` / `lightgbm` | 使用相应后端或原生 TreeSHAP |
| `dataframes` | 读写 pandas、Polars 表格 |
| `plotting` | 调用 `plot_importance()` |

<a id="select"></a>

## 1. 在新数据上复用筛选结果

用十项基线指标做回归，哪些值得保留？先在训练集上用 `select_features` 筛选，再用 `return_selector=True` 取回拟合好的选择器。糖尿病数据集的预测目标是连续数值，但记录为整数。显式设置 `task="regression"`，可以避免把它当成分类标签。

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from skselect import select_features

data = load_diabetes(scaled=False)
train, test, y_train, _ = train_test_split(
    data.data, data.target, random_state=7
)
train_small, selector = select_features(
    train, y_train, method="gain", backend="sklearn",
    task="regression", random_state=7, return_selector=True,
)
test_small = selector.transform(test)
print(selector.get_feature_names_out(data.feature_names).tolist())
print(train_small.shape, test_small.shape)
```

```text
['bmi', 'bp', 's5']
(331, 3) (111, 3)
```

训练集和测试集保留了相同的三列，顺序也一致。对 NumPy 数组，可以用 `get_feature_names_out` 把列的位置对应到原始列名。如果输入是[带列名的表格](#frames)，可以直接读 `selector.selected_features_`。

这里指定 `backend="sklearn"`，确保安装其他扩展后仍使用同一后端。未指定估计器时，`backend="auto"` 依次尝试 XGBoost、LightGBM 和 scikit-learn 的直方图梯度提升模型。

<a id="pipeline"></a>

## 2. 在交叉验证中选择特征数量

分类模型的特征数量上限设为三列还是五列？下面先用岭分类器给特征打分，再对保留的列做标准化并训练逻辑回归。参数名前加 `select__` 可以调选择器的参数，加 `model__` 可以调预测模型的参数。

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import make_selection_pipeline

data = load_breast_cancer()
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe = make_selection_pipeline(
    model, method="gain", selector_estimator=RidgeClassifier(), random_state=7
)
params = {
    "select__max_features": [3, 5],
    "model__logisticregression__class_weight": [None, "balanced"],
}
search = GridSearchCV(
    pipe, params, cv=3, scoring="roc_auc", error_score="raise"
)
scores = cross_val_score(
    search, data.data, data.target, cv=5,
    scoring="roc_auc", error_score="raise",
)
print("Mean outer ROC AUC", scores.mean().round(3))

search.fit(data.data, data.target)
selector = search.best_estimator_.named_steps["select"]
print(", ".join(selector.get_feature_names_out(data.feature_names)))
```

内层三折选择特征数量上限和类别权重，外层五折评估整套调参流程对新样本的预测效果。最后运行 `search.fit`，在全部数据上重新搜索并拟合供后续预测使用的模型。它保留的列可能与任一外层折不同。

流水线默认至少保留一列。比较 `selector.raw_support_` 和 `selector.get_support()`，可以看到数量限制是否改变了筛选结果。

<a id="validation"></a>

## 3. 衡量单个特征对预测误差的影响

打乱哪一项测量，模型的预测误差会上升最多？`permutation` 在单独提供的验证集上衡量打乱后评分下降了多少。这里使用平均绝对误差（MAE），设置 `greater_is_better=False` 让评分等于负 MAE，因此正的重要性数值表示误差增加。

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skselect import FeatureSelector

data = load_diabetes(scaled=False)
train, valid, y_train, y_valid = train_test_split(
    data.data, data.target, test_size=0.3, random_state=11
)
selector = FeatureSelector(
    make_pipeline(StandardScaler(), Ridge()),
    method="permutation", task="regression", n_repeats=10,
    scoring=make_scorer(mean_absolute_error, greater_is_better=False),
    random_state=11,
).fit(train, y_train, X_val=valid, y_val=y_valid)

j = selector.importances_.argmax()
print(data.feature_names[j], f"{selector.importances_[j]:.2f}")
```

```text
bmi 12.95
```

在十次置换中，打乱 `bmi` 让 MAE 平均增加了 12.95。用 `selector.importances_std_[j]` 查看各次结果的波动。也可以直接指定 `"roc_auc"` 或 `"neg_root_mean_squared_error"` 等评分名称。

验证集已经参与筛选，最终评估要另留测试集。做外层交叉验证时，每一折都要从自己的训练集里划出验证集。详见[置换重要性](methods.md#permutation)。

<a id="correlated"></a>

## 4. 比较相关特征

需要 `xgboost`。用 6 列信号生成预测目标，再加入 6 列与信号高度相关的代理特征和 18 列独立噪声。用相同的训练数据比较条件置换重要性（CPI）和 Knockoff+。如果只安装了基础包，可以先看[两个温度读数的例子](index.md#correlated)。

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

## 5. 新订单的列顺序变了怎么办？

需要 `dataframes`。快递公司用历史订单估算运费。在这组模拟数据里，运费取决于距离和服务类型，与重量无关。新订单把重量放在首列，还有一条记录缺少距离。

```python
import numpy as np
import pandas as pd
import polars as pl
from skselect import FeatureSelector

rng = np.random.default_rng(42)
km = rng.uniform(1, 50, 300)
service = np.tile(["standard", "express"], 150)
orders = {"km": km, "service": service, "kg": rng.uniform(0.1, 5, 300)}
fee = 5 + 0.2 * km + 6 * (service == "express") + rng.normal(0, 0.5, 300)
incoming = {
    "kg": [1.2, 3.5], "service": ["express", "standard"], "km": [4.2, np.nan]
}

for Frame in (pd.DataFrame, pl.DataFrame):
    selector = FeatureSelector(
        method="gain", backend="sklearn",
        preserve_dataframe=True, random_state=42,
    ).fit(Frame(orders), fee)
    kept = selector.transform(Frame(incoming))
    assert list(kept.columns) == selector.selected_features_
    print(kept)
```

两种表格都按训练时的顺序输出 `km` 和 `service`。设置 `preserve_dataframe=True` 后，原始服务类型和缺失的距离都会保留。若预测模型不接受缺失值或原始类别，请在预测流水线里加入插补或编码步骤。

使用数值输出时，训练中没出现过的类别会编码为 `NaN`。混合类型的 NumPy 数组可以显式指定 `feature_types=["q", "c", "q"]`。Polars 的 `LazyFrame` 会在拟合或转换前收集为 `DataFrame`。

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
changed = sel.raw_support_ != sel.get_support()
print("Columns changed by count limits", changed.nonzero()[0])
ax = sel.plot_importance(top_n=8)
ax.figure.savefig("importance.png", dpi=150, bbox_inches="tight")
```

还可以下载[完整示例脚本](../examples/quickstart_demo.py)。参数定义见 [API 参考](api_reference.md)，方法选择和统计假设见[选择方法](methods.md)。
