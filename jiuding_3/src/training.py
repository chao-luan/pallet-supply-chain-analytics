# -*- coding: utf-8 -*-
"""
training.py - 训练入口 (优化版)
"""

import os
import json
import logging
from datetime import datetime

import pandas as pd
from src.stable_pallet import StablePalletPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_full_and_save(
    data_path: str = "processed/merged_overdue_dataset.csv",
    model_path: str = "model3/stable_pallet_models.pkl",
) -> str:
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    df = pd.read_csv(data_path)
    predictor = StablePalletPredictor()
    df = predictor.prepare_data(df)
    ok_users = predictor.train_models(df)

    if ok_users == 0:
        logger.error("没有成功训练任何用户模型!")
        return ""

    predictor.save_models(model_path)

    meta = {
        "train_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_path": data_path,
        "model_path": model_path,
        "trained_user_models": ok_users,
    }
    meta_path = os.path.splitext(model_path)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"训练完成: {ok_users} 用户, meta: {meta_path}")
    return meta_path
