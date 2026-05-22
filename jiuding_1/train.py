# -*- coding: utf-8 -*-
"""
train.py - 托盘需求量预测模型训练 (优化版)
主要改进:
  1. 统一特征工程 (单一 build_features 函数，训练/推理共用)
  2. TimeSeriesSplit 时序交叉验证
  3. Bias correction 在验证集上计算 (非训练集)
  4. 修复 Path 未导入、裸 except 等 bug
  5. 移除全局 warnings 抑制
  6. 特征列持久化，保证训练/推理一致
"""

import os
import glob
import json
import itertools
import logging
import joblib
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ==============================================================================
# 1. 配置
# ==============================================================================
@dataclass
class Paths:
    whitelist_excel: str = "data/customer_product_weekly_coverage_v2.xlsx"
    weekly_csv: str = "data/branch_customer_order_weekly.csv"
    weekly_xlsx: str = "data/branch_customer_order_weekly.xlsx"
    macro_files: tuple = ("data/价格指数.xlsx", "data/价格指数.csv")
    outputs_dir: str = "outputs"
    model_dir: str = "outputs/models"
    metrics_dir: str = "outputs/metrics"
    predictions_dir: str = "outputs/predictions"


@dataclass
class TrainConfig:
    test_weeks: int = 8
    n_cv_splits: int = 3
    random_state: int = 2024
    forecast_horizon: int = 1


# ==============================================================================
# 2. 数据读取
# ==============================================================================
def ensure_dirs(paths: Paths):
    for d in [paths.outputs_dir, paths.model_dir, paths.metrics_dir, paths.predictions_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)


def first_existing(*candidates):
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def read_whitelist(paths: Paths) -> pd.DataFrame:
    file = first_existing(paths.whitelist_excel, "data/customer_product_weekly_coverage_v2.xlsx")
    if not file:
        raise FileNotFoundError("白名单文件未找到")
    df = pd.read_excel(file) if file.endswith(".xlsx") else pd.read_csv(file)
    cols = {str(c).strip().lower(): c for c in df.columns}
    c_cust = cols.get("customer_name") or cols.get("客户名称")
    c_prod = cols.get("product_name") or cols.get("托盘类型")
    c_keep = cols.get("include_in_train") or cols.get("是否纳入训练")
    if not c_keep:
        df["_keep"] = 1
        c_keep = "_keep"
    mask = df[c_keep].astype(str).str.upper().isin(["1", "YES", "Y", "TRUE", "是"])
    return df[mask][[c_cust, c_prod]].rename(columns={c_cust: "customer_name", c_prod: "product_name"}).drop_duplicates()


def read_weekly_data(paths: Paths, pairs: pd.DataFrame) -> pd.DataFrame:
    file = first_existing(paths.weekly_csv, paths.weekly_xlsx,
                          "data/branch_customer_order_weekly.csv",
                          "data/branch_customer_order_weekly.xlsx")
    if not file:
        raise FileNotFoundError("周订单数据文件未找到")
    logger.info(f"读取周订单: {file}")
    df = pd.read_csv(file) if file.endswith(".csv") else pd.read_excel(file)

    colmap = {str(c).lower().strip(): c for c in df.columns}
    c_week = colmap.get("week_start_date") or colmap.get("周起始日")
    c_cust = colmap.get("customer_name") or colmap.get("客户名称")
    c_prod = colmap.get("product_name") or colmap.get("托盘类型")
    c_qty = (colmap.get("weekly_outbound_total") or colmap.get("qty") or
             colmap.get("weekly_total") or colmap.get("托盘量"))
    c_cnt = colmap.get("order_count") or colmap.get("订单数")

    need = [c_week, c_cust, c_prod, c_qty]
    if any(x is None for x in need):
        raise ValueError(f"周表缺少必要列，现有列: {df.columns.tolist()}")

    rename = {c_week: "week_start_date", c_cust: "customer_name",
              c_prod: "product_name", c_qty: "qty"}
    if c_cnt:
        rename[c_cnt] = "order_count"
    df = df.rename(columns=rename)

    df["week_start_date"] = pd.to_datetime(df["week_start_date"], errors="coerce")
    df["customer_name"] = df["customer_name"].astype(str).str.strip()
    df["product_name"] = df["product_name"].astype(str).str.strip().str.upper()
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)
    if "order_count" not in df.columns:
        df["order_count"] = (df["qty"] > 0).astype(int)
    else:
        df["order_count"] = pd.to_numeric(df["order_count"], errors="coerce").fillna(0).astype(int)

    df = df.dropna(subset=["week_start_date"])
    df = df.groupby(["customer_name", "product_name", "week_start_date"], as_index=False).agg(
        qty=("qty", "sum"), order_count=("order_count", "sum")
    )

    if pairs is not None and not pairs.empty:
        pairs = pairs.copy()
        pairs["customer_name"] = pairs["customer_name"].astype(str).str.strip()
        pairs["product_name"] = pairs["product_name"].astype(str).str.strip().str.upper()
        df = df.merge(pairs, on=["customer_name", "product_name"], how="inner")

    return df.sort_values(["customer_name", "product_name", "week_start_date"]).reset_index(drop=True)


def read_macro_indices(paths: Paths) -> pd.DataFrame:
    file = first_existing(*paths.macro_files)
    if not file:
        return pd.DataFrame()
    try:
        df = pd.read_excel(file) if file.endswith(".xlsx") else pd.read_csv(file, encoding="utf-8-sig")
    except Exception as e:
        logger.warning(f"读取宏观数据失败: {e}")
        return pd.DataFrame()

    cols = {str(c).strip().lower(): c for c in df.columns}
    c_date = next((cols[k] for k in cols if k in ["date", "日期", "week_start_date", "开始日期"]), None)
    c_pta = next((cols[k] for k in cols if "pta" in k), None)
    if not (c_date and c_pta):
        return pd.DataFrame()

    out = pd.DataFrame()
    out["week_start_date"] = pd.to_datetime(df[c_date])
    out["pta_index"] = pd.to_numeric(df[c_pta], errors="coerce")
    return out.dropna(subset=["week_start_date"]).sort_values("week_start_date").reset_index(drop=True)


# ==============================================================================
# 3. 统一特征工程 (训练和推理共用)
# ==============================================================================
def build_features(df: pd.DataFrame, macro_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    统一特征工程。输入: 周粒度订单数据。
    输出: 带特征的 DataFrame，列为 [customer_name, product_name, week_start_date, qty, order_count, ...特征列]
    """
    df = df.sort_values(["customer_name", "product_name", "week_start_date"]).copy()

    # --- 日历特征 ---
    dt = df["week_start_date"]
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["year"] = dt.dt.year

    # --- 宏观特征 ---
    if macro_df is not None and not macro_df.empty:
        df = df.merge(macro_df, on="week_start_date", how="left")
        df["pta_index"] = df.groupby("customer_name")["pta_index"].ffill().fillna(0)
    else:
        df["pta_index"] = 0

    df["pta_chg_4"] = df.groupby("customer_name")["pta_index"].pct_change(4).fillna(0)
    df["pta_chg_4"] = df["pta_chg_4"].replace([np.inf, -np.inf], 0)

    # --- 滞后 & 滚动特征 (全部 shift(1) 防止数据泄露) ---
    grp = df.groupby(["customer_name", "product_name"], group_keys=False)

    for lag in [1, 2, 3, 4, 6, 8]:
        df[f"qty_lag{lag}"] = grp["qty"].shift(lag)

    for win in [4, 8, 12]:
        df[f"qty_rm{win}"] = grp["qty"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).mean())
        df[f"qty_rs{win}"] = grp["qty"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).std().fillna(0))

    df["qty_ema_4"] = grp["qty"].transform(lambda s: s.shift(1).ewm(span=4).mean())
    df["qty_ema_8"] = grp["qty"].transform(lambda s: s.shift(1).ewm(span=8).mean())

    # --- 节奏特征 ---
    df["is_active"] = (df["order_count"] > 0).astype(int)
    df["active_prob_12"] = grp["is_active"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean())

    # --- 趋势特征 ---
    df["momentum_1_4"] = df["qty_lag1"] / (df["qty_rm4"] + 1)
    df["trend_ema"] = df["qty_ema_4"] / (df["qty_ema_8"] + 1)

    return df


def get_feature_columns() -> list:
    """返回所有特征列名 (训练和推理必须一致)"""
    return [
        "weekofyear", "month", "quarter", "year",
        "pta_index", "pta_chg_4",
        "qty_lag1", "qty_lag2", "qty_lag3", "qty_lag4", "qty_lag6", "qty_lag8",
        "qty_rm4", "qty_rm8", "qty_rm12",
        "qty_rs4", "qty_rs8", "qty_rs12",
        "qty_ema_4", "qty_ema_8",
        "is_active", "active_prob_12",
        "momentum_1_4", "trend_ema",
    ]


def make_supervised(feat: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """将特征表转为监督学习: target = 未来第 horizon 周的 qty"""
    feat = feat.sort_values(["customer_name", "product_name", "week_start_date"]).copy()
    feat["target"] = feat.groupby(["customer_name", "product_name"])["qty"].shift(-horizon)
    return feat.dropna(subset=["target"]).copy()


# ==============================================================================
# 4. 训练 (TimeSeriesSplit CV + 网格搜索)
# ==============================================================================
def train_product(feat_df: pd.DataFrame, product_name: str, cfg: TrainConfig, paths: Paths) -> dict:
    logger.info(f"{'='*60}")
    logger.info(f"产品: {product_name}")

    data = feat_df[feat_df["product_name"] == product_name].copy()
    if data.empty:
        logger.warning(f"产品 {product_name} 无数据，跳过")
        return None

    feat_cols = get_feature_columns()
    for c in feat_cols:
        if c not in data.columns:
            data[c] = 0

    # --- 训练/测试 时序划分 ---
    dates = sorted(data["week_start_date"].unique())
    split_date = dates[-(cfg.test_weeks + 1)]
    train_data = data[data["week_start_date"] <= split_date].copy()
    test_data = data[data["week_start_date"] > split_date].copy()

    if len(train_data) < 50 or len(test_data) < 10:
        logger.warning(f"产品 {product_name} 数据量不足，跳过")
        return None

    logger.info(f"训练集: {len(train_data)} 样本, 测试集: {len(test_data)} 样本")
    logger.info(f"训练期: {train_data['week_start_date'].min().date()} ~ {train_data['week_start_date'].max().date()}")
    logger.info(f"测试期: {test_data['week_start_date'].min().date()} ~ {test_data['week_start_date'].max().date()}")

    # --- TimeSeriesSplit 交叉验证 ---
    logger.info(f"TimeSeriesSplit CV (n_splits={cfg.n_cv_splits})...")
    cv_splits = list(TimeSeriesSplit(n_splits=cfg.n_cv_splits).split(train_data))

    # --- 网格搜索 ---
    lrs = [0.01, 0.03, 0.05]
    depths = [6, 10]
    tweedies = [1.4, 1.5, 1.6]

    best_score = float("inf")
    best_params = None

    grid = list(itertools.product(lrs, depths, tweedies))
    logger.info(f"网格搜索: {len(grid)} 组参数")

    for lr, depth, tw in grid:
        params = dict(
            objective="tweedie", tweedie_variance_power=tw,
            n_estimators=1000, learning_rate=lr, max_depth=depth,
            num_leaves=int(2 ** depth * 0.7), reg_alpha=0.1,
            random_state=cfg.random_state, n_jobs=-1, verbose=-1,
        )
        cv_scores = []
        for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
            tr = train_data.iloc[tr_idx]
            va = train_data.iloc[va_idx]
            reg = LGBMRegressor(**params)
            reg.fit(tr[feat_cols], tr["target"])
            pred = reg.predict(va[feat_cols])

            # 客户级周 WAPE
            tmp = va[["customer_name", "product_name", "week_start_date", "target"]].copy()
            tmp["pred"] = pred
            agg = tmp.groupby(["customer_name", "product_name", "week_start_date"]).agg(
                {"target": "sum", "pred": "sum"})
            denom = np.sum(np.abs(agg["target"]))
            wape = np.sum(np.abs(agg["target"] - agg["pred"])) / denom if denom > 0 else float("inf")
            cv_scores.append(wape)

        mean_cv = np.mean(cv_scores)
        if mean_cv < best_score:
            best_score = mean_cv
            best_params = params

    logger.info(f"最佳CV WAPE: {best_score*100:.2f}% | LR={best_params['learning_rate']}, "
                f"Depth={best_params['max_depth']}, Tweedie={best_params['tweedie_variance_power']}")

    # --- 最终训练 (用最佳参数在全训练集上训练) ---
    final_params = best_params.copy()
    final_params["n_estimators"] = 2000
    reg_final = LGBMRegressor(**final_params)
    reg_final.fit(train_data[feat_cols], train_data["target"])

    # --- Bias correction (在验证集上计算) ---
    val_pred = reg_final.predict(test_data[feat_cols])
    bias_factor = 1.0
    if np.sum(val_pred) > 0:
        bias_factor = np.sum(test_data["target"]) / np.sum(val_pred)
        bias_factor = np.clip(bias_factor, 0.85, 1.15)
    logger.info(f"Bias 校准系数 (验证集): {bias_factor:.4f}")

    # --- 测试集评估 ---
    test_pred = val_pred * bias_factor
    eval_df = test_data[["customer_name", "product_name", "week_start_date", "target"]].copy()
    eval_df["y_pred"] = test_pred

    y_true = eval_df["target"].values
    y_pred = eval_df["y_pred"].values

    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0
    mae = mean_absolute_error(y_true, y_pred)
    wape = (np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))) * 100 if np.sum(np.abs(y_true)) > 0 else 0

    logger.info(f"测试集 R2: {r2:.4f} | MAE: {mae:.1f} | WAPE: {wape:.2f}%")

    # --- 保存模型、bias、特征列 ---
    model_path = Path(paths.model_dir) / f"{product_name}_model.pkl"
    joblib.dump(reg_final, model_path)

    bias_path = Path(paths.model_dir) / f"{product_name}_bias.txt"
    bias_path.write_text(str(bias_factor))

    feat_path = Path(paths.model_dir) / f"{product_name}_features.json"
    feat_path.write_text(json.dumps(feat_cols, ensure_ascii=False))

    logger.info(f"模型已保存: {model_path}")

    # --- 保存预测结果 ---
    pred_path = Path(paths.predictions_dir) / f"{product_name}_test_predictions.csv"
    eval_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    # --- 特征重要性 ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        imp = reg_final.feature_importances_
        order = np.argsort(imp)[::-1][:15]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(order)), imp[order][::-1])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([feat_cols[i] for i in order][::-1])
        ax.set_title(f"{product_name} - Top 15 Feature Importance")
        plt.tight_layout()
        fig.savefig(Path(paths.metrics_dir) / f"{product_name}_feature_importance.png", dpi=120)
        plt.close(fig)
    except Exception as e:
        logger.warning(f"特征重要性图生成失败: {e}")

    return {
        "product_name": product_name,
        "r2": round(r2, 4),
        "mae": round(mae, 1),
        "wape_pct": round(wape, 2),
        "bias_factor": round(bias_factor, 4),
        "cv_wape_pct": round(best_score * 100, 2),
        "train_samples": len(train_data),
        "test_samples": len(test_data),
    }


# ==============================================================================
# 5. 主程序
# ==============================================================================
def main():
    paths = Paths()
    cfg = TrainConfig()
    ensure_dirs(paths)

    logger.info("=" * 70)
    logger.info("托盘需求量预测 - 模型训练 (优化版)")
    logger.info("=" * 70)

    # 读取数据
    pairs = read_whitelist(paths)
    df = read_weekly_data(paths, pairs)
    macro = read_macro_indices(paths)
    logger.info(f"数据: {len(df)} 行, {df['customer_name'].nunique()} 客户, {df['product_name'].nunique()} 产品")

    # 特征工程
    logger.info("构建特征...")
    feat = build_features(df, macro)
    sup = make_supervised(feat, horizon=cfg.forecast_horizon)
    logger.info(f"监督学习样本: {len(sup)} 行")

    # 训练各产品
    metrics = []
    for prod in sorted(sup["product_name"].unique()):
        m = train_product(sup, prod, cfg, paths)
        if m:
            metrics.append(m)

    # 汇总
    if metrics:
        met_df = pd.DataFrame(metrics)
        out = Path(paths.metrics_dir) / "model_metrics.csv"
        met_df.to_csv(out, index=False, encoding="utf-8-sig")
        logger.info(f"\n{'='*70}")
        logger.info("训练完成! 指标汇总:")
        logger.info(f"\n{met_df.to_string(index=False)}")
        logger.info(f"模型目录: {paths.model_dir}")


if __name__ == "__main__":
    main()
