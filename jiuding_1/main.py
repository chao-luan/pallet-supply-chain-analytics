# -*- coding: utf-8 -*-
"""
main.py - 销量预测 API 服务 (FastAPI)
启动命令: uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from datetime import datetime, timedelta

# 初始化 APP
app = FastAPI(title="托盘销量预测 API", version="v41")


# ===========================
# 1. 定义数据结构 (Request Body)
# ==============================================================================
class DailyRecord(BaseModel):
    date: str  # 日期，例如 "2025-12-01"
    qty: float  # 当日销量
    order_count: int  # 当日订单笔数 (如果没有传0)



class PredictRequest(BaseModel):
    product_name: str  # 产品名称: "FDY" 或 "POY"
    history_data: List[DailyRecord]  # 历史数据列表 (建议传最近 90 天)
    forecast_days: int = 28  # 需要预测未来几天 (默认 28 天)


# ===========================
# 2. 加载模型与配置
# ==============================================================================
MODELS = {}
BIAS_FACTORS = {}

# 尝试加载宏观数据 (如果文件存在)
try:
    # 假设宏观文件在 data 目录下，这部分是非必须的，没有就填 0
    MACRO_DF = pd.read_excel("data/价格指数.xlsx")
    # 简单的重命名，确保能 merge
    cols = {str(c).strip().lower(): c for c in MACRO_DF.columns}
    c_date = next((cols[k] for k in cols if k in ["date", "日期", "week_start_date"]), None)
    c_pta = next((cols[k] for k in cols if "pta" in k), None)

    if c_date and c_pta:
        MACRO_DF = MACRO_DF.rename(columns={c_date: "order_date", c_pta: "pta_index"})
        MACRO_DF["order_date"] = pd.to_datetime(MACRO_DF["order_date"])
    else:
        MACRO_DF = pd.DataFrame()
except:
    MACRO_DF = pd.DataFrame()


@app.on_event("startup")
def load_models():
    """服务启动时，自动加载 outputs/models 下的模型文件"""
    print("⏳ 正在加载模型...")
    for prod in ["FDY", "POY"]:
        try:
            # 1. 加载模型文件 (.pkl)
            model_path = f"outputs/models/{prod}_v39_model.pkl"  # 注意：train.py 里我们保存的文件名是 v39_model
            if os.path.exists(model_path):
                MODELS[prod] = joblib.load(model_path)
                print(f"   ✅ 模型加载成功: {prod}")
            else:
                print(f"   ⚠️ 未找到模型文件: {model_path}")

            # 2. 加载 Bias 系数 (.txt)
            bias_path = f"outputs/models/{prod}_bias.txt"
            if os.path.exists(bias_path):
                with open(bias_path, "r") as f:
                    BIAS_FACTORS[prod] = float(f.read().strip())
                print(f"   ✅ Bias系数加载成功: {prod} = {BIAS_FACTORS[prod]}")
            else:
                BIAS_FACTORS[prod] = 1.0  # 默认不校准

        except Exception as e:
            print(f"   ❌ 加载失败 {prod}: {e}")


# ===========================
# 3. 特征工程 (必须与 train.py v41 保持一致)
# ==============================================================================
def _build_features_api(df):
    # 确保按日期排序
    df = df.sort_values("order_date").copy()

    # 基础时间特征
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    df["dayofmonth"] = df["order_date"].dt.day
    df["month"] = df["order_date"].dt.month

    # 宏观特征 (合并或补0)
    if not MACRO_DF.empty:
        # 简单 merge，找不到就补0
        df = df.merge(MACRO_DF[["order_date", "pta_index"]], on="order_date", how="left")
        df["pta_index"] = df["pta_index"].ffill().fillna(0)
    else:
        df["pta_index"] = 0

    df["pta_rm7"] = df["pta_index"].shift(1).rolling(7, min_periods=1).mean()
    df["pta_chg_7"] = df["pta_index"] / df["pta_index"].shift(7) - 1
    df["pta_chg_7"] = df["pta_chg_7"].fillna(0)

    # 核心特征
    # 节奏特征
    df["is_active"] = (df["order_count"] > 0).astype(int)

    # 计算 days_since_last (简化逻辑)
    # 找到所有下单的日子
    active_mask = df["is_active"] == 1
    df.loc[active_mask, "last_active"] = df.loc[active_mask, "order_date"]
    # 向下填充
    df["last_active"] = df["last_active"].ffill()
    # 昨天为止的最后一次下单日期
    prev_active = df["last_active"].shift(1)
    df["days_since_last"] = (df["order_date"] - prev_active).dt.days.fillna(30)

    # 滚动 & EMA
    # 注意：shift(1) 是因为预测今天只能用昨天及以前的数据
    df["qty_max_7"] = df["qty"].shift(1).rolling(7, min_periods=1).max()
    df["active_prob_30"] = df["is_active"].shift(1).rolling(30, min_periods=1).mean()
    df["qty_ema_7"] = df["qty"].shift(1).ewm(span=7).mean()
    df["qty_ema_14"] = df["qty"].shift(1).ewm(span=14).mean()

    for l in [1, 2, 3, 7, 14, 21, 28]:
        df[f"qty_lag{l}"] = df["qty"].shift(l)
    for r in [7, 14, 30]:
        df[f"qty_rm{r}"] = df["qty"].shift(1).rolling(r, min_periods=1).mean()

    df["momentum_1_7"] = df["qty_lag1"] / (df["qty_rm7"] + 1)
    df["trend_ema"] = df["qty_ema_7"] / (df["qty_ema_14"] + 1)

    return df


# ===========================
# 4. 预测接口
# ==============================================================================
@app.post("/predict")
def predict(request: PredictRequest):
    prod = request.product_name
    if prod not in MODELS:
        raise HTTPException(status_code=400, detail=f"Model for {prod} not found. Available: {list(MODELS.keys())}")

    model = MODELS[prod]
    bias = BIAS_FACTORS.get(prod, 1.0)

    # 1. 转换传入的历史数据 -> DataFrame
    history_df = pd.DataFrame([r.dict() for r in request.history_data])
    history_df["order_date"] = pd.to_datetime(history_df["date"])
    history_df = history_df.sort_values("order_date")

    # 2. 准备递归预测
    last_date = history_df["order_date"].max()
    start_predict_date = last_date + timedelta(days=1)

    # 取最近 90 天作为 Buffer (用来算 Rolling)
    buffer_df = history_df.tail(90).copy()
    results = []

    # 需要用到的特征列 (硬编码 v41 用到的列，防止列顺序错乱)
    feature_cols = [
        "dayofweek", "is_weekend", "dayofmonth", "month",
        "pta_rm7", "pta_chg_7",
        "days_since_last", "qty_max_7", "active_prob_30",
        "qty_ema_7", "qty_ema_14",
        "qty_lag1", "qty_lag2", "qty_lag3", "qty_lag7", "qty_lag14", "qty_lag21", "qty_lag28",
        "qty_rm7", "qty_rm14", "qty_rm30",
        "momentum_1_7", "trend_ema"
    ]

    print(f"🔮 开始预测 {prod}, 起始日期: {start_predict_date.date()}, 预测天数: {request.forecast_days}")

    for i in range(request.forecast_days):
        curr_date = start_predict_date + timedelta(days=i)

        # 构造当天的空行
        new_row = pd.DataFrame([{
            "order_date": curr_date,
            "qty": np.nan,  # 待预测
            "order_count": 0,  # 待推断
            "product_name": prod,
            "customer_name": "API_User"  # 占位符
        }])

        # 拼接到 Buffer 末尾
        temp_df = pd.concat([buffer_df, new_row], ignore_index=True)

        # 计算特征 (只计算最后一行)
        feat_df = _build_features_api(temp_df)
        target_row = feat_df.iloc[[-1]].copy()

        # 补齐可能缺失的列 (比如 pta 相关)
        for c in feature_cols:
            if c not in target_row.columns:
                target_row[c] = 0

        # 预测
        pred_raw = model.predict(target_row[feature_cols])[0]
        pred_raw = max(0, pred_raw)  # 销量不能为负

        # 校准 & 取整 (v39 落地逻辑: 向上取整)
        pred_final = int(np.ceil(pred_raw * bias))

        # 将预测值填回 Buffer (用于预测明天)
        # 注意: 如果预测值很小，order_count 设为 0；如果较大(>10)，设为 1
        # 这会影响 days_since_last 的计算
        last_idx = temp_df.index[-1]
        temp_df.loc[last_idx, "qty"] = pred_final
        temp_df.loc[last_idx, "order_count"] = 1 if pred_final > 10 else 0

        # 存结果
        results.append({
            "date": curr_date.strftime("%Y-%m-%d"),
            "pred_qty": pred_final
        })

        # 滚动 Buffer (保持最近 90 天)
        buffer_df = temp_df.tail(90)

    return {
        "status": "success",
        "product": prod,
        "bias_factor": bias,
        "forecast": results
    }


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)