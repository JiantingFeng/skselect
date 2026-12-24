"""End-to-end runnable quickstart demo for skselect."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

from skselect import (
    FeatureSelector,
    TwoStageFeatureSelector,
    make_collinear_synthetic,
    make_selection_pipeline,
    select_features,
)


def main() -> None:
    X_raw, y, meta = make_collinear_synthetic(
        n_samples=1000,
        n_features=30,
        n_informative=6,
        n_redundant_collinear=6,
        rho=0.90,
        task="regression",
        random_state=42,
    )
    cols = [
        f"sig_{i}" if i < 6 else (f"proxy_{i - 6}" if i < 12 else f"noise_{i - 12}")
        for i in range(30)
    ]
    df = pd.DataFrame(X_raw, columns=cols)

    # 1. One-line functional API (auto mode -> CPI for P <= 80).
    df_sel, sel = select_features(
        df, y, return_selector=True, fdr=0.10, random_state=42
    )
    print("=== 1. One-line select_features (auto mode) ===")
    print(f"Input shape: {df.shape} -> Selected shape: {df_sel.shape}")
    print(f"Effective method: {sel.effective_method_}")
    print(sel.report(top_n=12))

    # 2. DataFrame with missing values & categorical column.
    rng = np.random.default_rng(7)
    df_dirty = df.copy()
    df_dirty.loc[rng.random(len(df_dirty)) < 0.08, "sig_0"] = np.nan
    df_dirty["cat_noise"] = pd.Categorical(rng.choice(["A", "B", "C"], size=len(df)))
    sel_dirty = FeatureSelector(
        method="cpi", fdr=0.10, preserve_dataframe=True, random_state=7
    )
    out_dirty = sel_dirty.fit_transform(df_dirty, y)
    print("\n=== 2. NaN + Categorical handling ===")
    print(
        f"Selected {sel_dirty.n_features_selected_}/{sel_dirty.n_features_in_} "
        f"(output type: {type(out_dirty).__name__})"
    )

    # 3. Fit the selector separately in each cross-validation fold.
    pipe = make_selection_pipeline(
        Ridge(alpha=1.0),
        method="cpi",
        fdr=0.10,
        random_state=42,
    )
    r2 = cross_val_score(pipe, df, y, cv=3, scoring="r2")
    print(
        f"\n=== 3. Pipeline 3-fold CV R2 ===\nMean R2: {r2.mean():.3f} ± {r2.std():.3f}"
    )

    # 4. Cross-backend TwoStageFeatureSelector.
    ts = TwoStageFeatureSelector(
        stage1_method="gain",
        stage1_backend="lightgbm",
        stage1_keep_ratio=0.5,
        stage2_method="cpi",
        stage2_backend="xgboost",
        stage2_params={"fdr": 0.10},
        random_state=42,
    ).fit(df, y)
    print("\n=== 4. TwoStageFeatureSelector (LightGBM -> XGBoost CPI) ===")
    print(
        f"Stage 1 kept: {int(ts.stage1_support_.sum())}, Final: {ts.selected_features_}"
    )
    _ = meta


if __name__ == "__main__":
    main()
