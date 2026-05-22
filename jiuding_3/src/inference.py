# -*- coding: utf-8 -*-
"""
inference.py - 预测入口 (优化版)
"""

import os
import pandas as pd
import logging

from src.stable_pallet import StablePalletPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def predict_future_30d_daily(
    data_path: str = "processed/merged_overdue_dataset.csv",
    model_path: str = "model3/stable_pallet_models.pkl",
    days: int = 30,
    save_csv_path: str = "result3/stable_predictions_30days.csv",
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(save_csv_path) or ".", exist_ok=True)

    df = pd.read_csv(data_path)
    predictor = StablePalletPredictor()
    df = predictor.prepare_data(df)
    predictor.load_models(model_path)

    pred_df = predictor.predict(df, days=days)

    if not pred_df.empty:
        pred_df["date"] = pd.to_datetime(pred_df["date"]).dt.strftime("%Y-%m-%d")

    pred_df.to_csv(save_csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"预测结果已保存: {save_csv_path}, {len(pred_df)} 行")
    return pred_df
