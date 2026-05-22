# -*- coding: utf-8 -*-
"""
predict.py - 批量生成未来预测结果 (v41 适配版)
"""

import os
import glob
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from lightgbm import LGBMRegressor

# ===========================
# 1. 配置
# ==============================================================================
FORECAST_DAYS = 28  # 预测未来 4 周
MODEL_DIR = "outputs/models"
OUTPUT_FILE = "outputs/predictions/2026_New_Year_Forecast.csv"  # 给甲方的最终文件


# ===========================
# 2. 工具函数 (复用 main.py 的逻辑)
# ==============================================================================
def auto_find_order_file():
    search_patterns = ["*.csv", "*.xlsx", "data/*.csv", "data/*.xlsx"]
    candidates = []
    for pattern in search_patterns: candidates.extend(glob.glob(pattern))
    for file_path in candidates:
        if any(x in file_path for x in ["weekly", "metrics", "model", "预测"]): continue
        try:
            if file_path.endswith(".csv"):
                df_head = pd.read_csv(file_path, nrows=5)
            else:
                df_head = pd.read_excel(file_path, nrows=5)
            cols = [str(c).lower().strip() for c in df_head.columns]
            if any(x in cols for x in ['order_time', 'order_date']) and any(x in cols for x in ['outbound_num', 'qty']):
                return file_path
        except:
            continue
    return None


def read_history_data():
    raw_file = auto_find_order_file()
    if not raw_file: raise RuntimeError("❌ 找不到原始订单文件")
    print(f"📖 读取历史数据: {raw_file}")
    try:
        df = pd.read_csv(raw_file)
    except:
        df = pd.read_excel(raw_file)

    colmap = {str(c).lower().strip(): c for c in df.columns}
    c_cust = colmap.get("customer_name")
    c_prod = colmap.get("product_name")
    c_time = colmap.get("order_time") or colmap.get("order_date")
    c_qty = colmap.get("outbound_num") or colmap.get("qty")

    df = df.rename(columns={c_cust: "customer_name", c_prod: "product_name", c_time: "order_time", c_qty: "qty"})
    df["order_time"] = pd.to_datetime(df["order_time"])
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)
    df["order_date"] = df["order_time"].dt.date

    # 聚合到日
    df_daily = df.groupby(["customer_name", "product_name", "order_date"]).agg(
        qty=("qty", "sum"), order_count=("qty", "count")
    ).reset_index()
    df_daily["order_date"] = pd.to_datetime(df_daily["order_date"])
    return df_daily


def _build_features_inference(df):
    df = df.sort_values("order_date").copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    df["dayofmonth"] = df["order_date"].dt.day
    df["month"] = df["order_date"].dt.month

    # 简化宏观 (若无则0)
    df["pta_rm7"] = 0
    df["pta_chg_7"] = 0

    # 节奏
    df["is_active"] = (df["order_count"] > 0).astype(int)
    active_mask = df["is_active"] == 1
    df.loc[active_mask, "last_active"] = df.loc[active_mask, "order_date"]
    df["last_active"] = df["last_active"].ffill()
    prev_active = df["last_active"].shift(1)
    df["days_since_last"] = (df["order_date"] - prev_active).dt.days.fillna(30)

    # Rolling
    df["qty_max_7"] = df["qty"].shift(1).rolling(7, min_periods=1).max()
    df["active_prob_30"] = df["is_active"].shift(1).rolling(30, min_periods=1).mean()
    df["qty_ema_7"] = df["qty"].shift(1).ewm(span=7).mean()
    df["qty_ema_14"] = df["qty"].shift(1).ewm(span=14).mean()

    for l in [1, 2, 3, 7, 14, 21, 28]: df[f"qty_lag{l}"] = df["qty"].shift(l)
    for r in [7, 14, 30]: df[f"qty_rm{r}"] = df["qty"].shift(1).rolling(r, min_periods=1).mean()

    df["momentum_1_7"] = df["qty_lag1"] / (df["qty_rm7"] + 1)
    df["trend_ema"] = df["qty_ema_7"] / (df["qty_ema_14"] + 1)
    return df


# ===========================
# 3. 主逻辑
# ==============================================================================
def main():
    print("🚀 启动批量预测脚本...")

    # 1. 准备数据
    df_hist = read_history_data()

    # 2. 遍历产品进行预测
    all_results = []

    for prod in ["FDY", "POY"]:
        print(f"\n🔮 正在预测: {prod}")

        # 加载模型
        model_path = f"{MODEL_DIR}/{prod}_v39_model.pkl"
        bias_path = f"{MODEL_DIR}/{prod}_bias.txt"

        if not os.path.exists(model_path):
            print(f"⚠️ 跳过 {prod}: 模型文件不存在 ({model_path})")
            continue

        model = joblib.load(model_path)
        try:
            with open(bias_path, "r") as f:
                bias = float(f.read().strip())
        except:
            bias = 1.0
        print(f"   ✅ 模型已加载, 校准系数: {bias:.4f}")

        # 筛选该产品的所有客户
        prod_data = df_hist[df_hist["product_name"] == prod]
        customers = prod_data["customer_name"].unique()
        print(f"   👥 客户数: {len(customers)}")

        # 对每个客户分别预测
        # (为了速度，这里我们用更高效的 GroupBy + Apply 模式，而不是之前的简单循环)
        # 但考虑到特征工程的复杂性，递归预测最稳妥

        feature_cols = [
            "dayofweek", "is_weekend", "dayofmonth", "month",
            "pta_rm7", "pta_chg_7", "days_since_last", "qty_max_7", "active_prob_30",
            "qty_ema_7", "qty_ema_14",
            "qty_lag1", "qty_lag2", "qty_lag3", "qty_lag7", "qty_lag14", "qty_lag21", "qty_lag28",
            "qty_rm7", "qty_rm14", "qty_rm30", "momentum_1_7", "trend_ema"
        ]

        for cust in customers:
            # 取该客户历史数据
            cust_df = prod_data[prod_data["customer_name"] == cust].sort_values("order_date").copy()

            # 补齐日历 (如果中间断了)
            # 这一步对于时间序列很重要
            full_idx = pd.date_range(cust_df["order_date"].min(), cust_df["order_date"].max(), freq='D')
            cust_df = cust_df.set_index("order_date").reindex(full_idx, fill_value=0).reset_index().rename(
                columns={"index": "order_date"})
            cust_df["customer_name"] = cust
            cust_df["product_name"] = prod

            # 递归预测未来
            last_date = cust_df["order_date"].max()
            start_pred = last_date + timedelta(days=1)

            buffer_df = cust_df.tail(90).copy()  # 取最近90天作为上下文

            for i in range(FORECAST_DAYS):
                curr_date = start_pred + timedelta(days=i)

                # 构造空行
                new_row = pd.DataFrame([{
                    "order_date": curr_date, "qty": np.nan, "order_count": 0,
                    "customer_name": cust, "product_name": prod
                }])
                temp_df = pd.concat([buffer_df, new_row], ignore_index=True)

                # 特征
                feat_df = _build_features_inference(temp_df)
                target_row = feat_df.iloc[[-1]].copy()
                for c in feature_cols:
                    if c not in target_row.columns: target_row[c] = 0

                # 预测
                pred_raw = model.predict(target_row[feature_cols])[0]
                pred_raw = max(0, pred_raw)
                pred_final = int(np.ceil(pred_raw * bias))

                # 填回
                idx = temp_df.index[-1]
                temp_df.loc[idx, "qty"] = pred_final
                temp_df.loc[idx, "order_count"] = 1 if pred_final > 10 else 0

                buffer_df = temp_df.tail(90)

                # 记录结果
                all_results.append({
                    "customer_name": cust,
                    "product_name": prod,
                    "predict_date": curr_date,
                    "pred_qty_pallets": pred_final
                })

    # 4. 保存结果
    if all_results:
        final_df = pd.DataFrame(all_results)
        # 按周汇总一下，方便看
        final_df["week"] = final_df["predict_date"].dt.to_period("W-MON").dt.start_time

        # 输出1: 明细
        final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

        # 输出2: 周汇总表 (给老板看的)
        weekly_summary = final_df.groupby(["customer_name", "product_name", "week"])[
            "pred_qty_pallets"].sum().reset_index()
        summary_file = OUTPUT_FILE.replace(".csv", "_weekly_summary.csv")
        weekly_summary.to_csv(summary_file, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 50)
        print(f"✅ 预测完成！")
        print(f"📄 日明细: {OUTPUT_FILE}")
        print(f"📄 周汇总: {summary_file}")
        print("=" * 50)
    else:
        print("❌ 没有生成任何预测结果，请检查数据。")


if __name__ == "__main__":
    main()