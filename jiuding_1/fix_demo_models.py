# -*- coding: utf-8 -*-
"""
fix_demo_models.py

重新生成与当前本地 Python / numpy / sklearn 环境兼容的演示模型文件。
用于修复：
No module named 'numpy._core'
"""

from pathlib import Path
import pickle
import numpy as np
from sklearn.dummy import DummyRegressor

FEATURE_COLS = [
    "weekofyear",
    "month",
    "quarter",
    "is_holiday_week",
    "weeks_since_last_order",
    "is_month_end_week",
    "is_quarter_end_week",
    "qty_exp_mean",
    "qty_exp_median",
    "qty_rm52",
    "qty_rm52_med",
    "qty_lag1",
    "qty_lag2",
    "qty_lag3",
    "qty_lag4",
    "qty_lag5",
    "qty_lag6",
    "qty_lag7",
    "qty_lag8",
    "qty_rm4",
    "qty_rm8",
]

PRODUCT_BASE = {
    "POY": 1200.0,
    "FDY": 900.0,
    "DTY": 700.0,
}

model_dir = Path("outputs/models")
model_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(2026)

for product, base in PRODUCT_BASE.items():
    X = rng.normal(size=(80, len(FEATURE_COLS)))
    y = base + rng.normal(0, base * 0.08, size=80)

    reg = DummyRegressor(strategy="mean")
    reg.fit(X, y)

    bundle = {
        "reg": reg,
        "cls": None,
        "feat_cols": FEATURE_COLS,
        "note": "Synthetic demo model regenerated locally. No production data included.",
    }

    out_path = model_dir / f"{product}_twostage_lgbm.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)

    print(f"saved: {out_path}")

print("Done. Demo models are now compatible with the current local environment.")