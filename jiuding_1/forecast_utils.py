# -*- coding: utf-8 -*-
"""
forecast_utils.py

功能一：客户托盘需求预测 - 预测侧工具函数

主要功能：
- 读取白名单（客户×托盘类型）
- 列出产品、客户
- 载入训练好的 LightGBM 模型
- 从历史周数据构造特征
- 递推多周预测（关闭分类闸门，只用回归模型）
- 记录/恢复上次在网页端选择的产品和客户
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd

# ------------------ 配置兜底 ------------------
try:
    # 如果你工程里有单独的 config.py，就优先用里面的定义
    from config import Paths as CfgPaths, DBConfig as CfgDBConfig, TrainConfig as CfgTrainConfig

    Paths = CfgPaths
    DBConfig = CfgDBConfig
    TrainConfig = CfgTrainConfig

except Exception:
    # 否则使用这里的兜底配置（与之前我们约定的一致）
    @dataclass
    class DBConfig:
        host: str = "YOUR_DB_HOST"
        port: int = 3306
        user: str = "YOUR_DB_USER"
        password: str = "YOUR_DB_PASSWORD"
        database_orders: str = "share_pallet_YOUR_DB_USER"
        database_ops: str = "YOUR_OPS_DATABASE"

    @dataclass
    class Paths:
        # 白名单
        whitelist_excel: str = "data/customer_product_weekly_coverage_v2.xlsx"
        # 历史“周聚合”数据缓存（可用 parquet / csv）
        weekly_orders_parquet: str = "outputs/cache/weekly_orders.parquet"
        weekly_orders_csv: str = "outputs/cache/weekly_orders.csv"
        # 模型目录
        model_dir: str = "outputs/models"
        # 网页端记忆最近选择
        last_selection_json: str = "outputs/last_selection.json"

    @dataclass
    class TrainConfig:
        seq_len: int = 8
        test_weeks: int = 8
        random_state: int = 2024
        n_estimators: int = 800
        learning_rate: float = 0.05
        num_leaves: int = 31
        max_depth: int = 6


# ------------------ 尝试复用 src.data_loader（如存在） ------------------
try:
    # 如果你的工程里已经有统一的数据读取逻辑，这里可以利用
    from src.data_loader import read_orders_weekly as _dl_read_orders_weekly
except Exception:
    _dl_read_orders_weekly = None

# 全局缓存，避免每次刷新网页都重新读文件
_WEEKLY_CACHE: Optional[pd.DataFrame] = None

# ============================================================
# 一、白名单相关
# ============================================================

def _read_whitelist_raw(paths: Paths) -> pd.DataFrame:
    """
    从 Excel 读取原始白名单表（客户×托盘类型覆盖情况）。
    表头典型示例：
        客户名称, 托盘类型, 首次下单周, 最近下单周, ..., 是否纳入训练
    """
    candidates: List[Path] = [
        Path(getattr(paths, "whitelist_excel", "data/customer_product_weekly_coverage_v2.xlsx")),
        Path("data/customer_product_weekly_coverage_v2.xlsx"),
        Path("customer_product_weekly_coverage_v2.xlsx"),
    ]
    file = None
    for c in candidates:
        if c.exists():
            file = c
            break
    if file is None:
        raise FileNotFoundError("未找到白名单文件 customer_product_weekly_coverage_v2.xlsx，请确认路径。")

    df = pd.read_excel(file)

    # 识别列名（中英文兼容）
    cols_map = {str(c).strip(): c for c in df.columns}
    col_cust = cols_map.get("客户名称") or cols_map.get("customer_name")
    col_prod = cols_map.get("托盘类型") or cols_map.get("product_name")
    col_keep = cols_map.get("是否纳入训练") or cols_map.get("include_in_train")

    if col_cust is None or col_prod is None:
        raise ValueError(
            "白名单缺少关键列 “客户名称/托盘类型（或 customer_name/product_name）”，"
            "当前列：%s" % list(df.columns)
        )

    if col_keep is None:
        # 如果没有“是否纳入训练”列，默认全部纳入
        col_keep = "__include_in_train__"
        df[col_keep] = 1

    # 统一成 0/1
    keep_raw = df[col_keep].astype(str).str.strip().str.upper()
    keep_flag = keep_raw.map({"1": 1, "YES": 1, "TRUE": 1, "Y": 1, "是": 1}).fillna(0).astype(int)
    df["_keep_"] = keep_flag

    # 仅保留纳入训练的 客户×托盘 类型
    pairs = (
        df[df["_keep_"] == 1][[col_cust, col_prod]]
        .rename(columns={col_cust: "customer_name", col_prod: "product_name"})
        .drop_duplicates()
        .reset_index(drop=True)
    )

    return pairs


def read_whitelist(paths: Paths) -> pd.DataFrame:
    """
    对外暴露的白名单读取函数：
    返回 DataFrame[customer_name, product_name]
    """
    pairs = _read_whitelist_raw(paths)
    # 保持字符串干净
    pairs["customer_name"] = pairs["customer_name"].astype(str).str.strip()
    pairs["product_name"] = pairs["product_name"].astype(str).str.strip()
    return pairs


def list_products(paths: Paths) -> List[str]:
    """
    返回白名单中所有托盘产品（如：['FDY','POY']）
    """
    pairs = read_whitelist(paths)
    return sorted(pairs["product_name"].dropna().astype(str).str.strip().unique().tolist())


def list_customers_by_product(paths: Paths, product_name: str) -> List[str]:
    """
    给定托盘类型，返回白名单中该产品下的所有客户名称
    """
    pairs = read_whitelist(paths)
    mask = pairs["product_name"].astype(str).str.strip() == str(product_name).strip()
    cust_list = sorted(pairs.loc[mask, "customer_name"].dropna().astype(str).str.strip().unique().tolist())
    return cust_list


# ============================================================
# 二、历史周数据（只读） & 特征构造
# ============================================================

def reload_weekly_orders(
    paths: Paths,
    db: Optional[DBConfig] = None,
    force_reload: bool = False
) -> pd.DataFrame:
    """
    加载“客户×托盘×周”的历史托盘使用量。

    优先顺序：
      1) 如果全局缓存已存在且不强制刷新，直接返回缓存
      2) 如果存在 outputs/cache/weekly_orders.parquet（或 paths.weekly_orders_parquet），用它
      3) 如果存在 outputs/cache/weekly_orders.csv（或 paths.weekly_orders_csv），用它
      4) 如果存在 data/branch_customer_order_weekly.xlsx，使用该 Excel（需包含：客户名称/托盘类型/周起始日/数量）
      5) 如果工程中提供了 src.data_loader.read_orders_weekly，则调用它（可结合 DBConfig）
    """
    global _WEEKLY_CACHE
    if (_WEEKLY_CACHE is not None) and (not force_reload):
        return _WEEKLY_CACHE.copy()

    # 1) 尝试本地缓存文件
    candidates: List[Path] = [
        Path(getattr(paths, "weekly_orders_parquet", "outputs/cache/weekly_orders.parquet")),
        Path("outputs/cache/weekly_orders.parquet"),
        Path(getattr(paths, "weekly_orders_csv", "outputs/cache/weekly_orders.csv")),
        Path("outputs/cache/weekly_orders.csv"),
        Path("data/branch_customer_order_weekly.xlsx"),
        Path("branch_customer_order_weekly.xlsx"),
    ]

    df: Optional[pd.DataFrame] = None
    for c in candidates:
        if c.exists():
            if c.suffix.lower() in [".parquet", ".pq"]:
                df = pd.read_parquet(c)
            elif c.suffix.lower() == ".csv":
                df = pd.read_csv(c, encoding="utf-8-sig")
            elif c.suffix.lower() in [".xlsx", ".xls"]:
                df = pd.read_excel(c)
            if df is not None:
                break

    # 2) 若无本地文件，尝试使用 src.data_loader.read_orders_weekly（如果存在）
    if df is None and _dl_read_orders_weekly is not None:
        df = _dl_read_orders_weekly(db)

    if df is None or df.empty:
        raise RuntimeError("无法加载历史周数据，请检查 weekly_orders_* 文件或 src.data_loader.read_orders_weekly。")

    # ---------- 列名对齐 ----------
    colmap = {str(c).strip().lower(): c for c in df.columns}

    def pick(*cands: str) -> Optional[str]:
        for k in cands:
            if k in colmap:
                return colmap[k]
        return None

    c_cust = pick("customer_name", "客户名称")
    c_prod = pick("product_name", "托盘类型", "type_name", "product")
    c_week = pick("week_start_date", "week", "周起始日", "日期", "date")
    c_qty = pick("qty", "weekly_outbound_total", "托盘量", "sum_qty", "数量", "total_qty")

    if any(x is None for x in [c_cust, c_prod, c_week, c_qty]):
        raise ValueError("历史周数据的列不完整，当前列为：%s" % list(df.columns))

    df = df.rename(
        columns={c_cust: "customer_name", c_prod: "product_name", c_week: "week_start_date", c_qty: "qty"}
    )

    df["customer_name"] = df["customer_name"].astype(str).str.strip()
    df["product_name"] = df["product_name"].astype(str).str.strip()
    df["week_start_date"] = pd.to_datetime(df["week_start_date"])

    # 对齐到“周一”为周起始
    df["week_start_date"] = df["week_start_date"].dt.to_period("W-MON").dt.start_time

    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0.0)

    # 防止重复（同一客户×产品×周）——全部求和
    df = (
        df.groupby(["customer_name", "product_name", "week_start_date"], as_index=False)
        .agg(qty=("qty", "sum"))
    )

    df = df.sort_values(["customer_name", "product_name", "week_start_date"]).reset_index(drop=True)

    _WEEKLY_CACHE = df.copy()
    return df


# ------------------ 周级特征（与训练阶段保持口径一致） ------------------

def build_cn_holiday_flags(df: pd.DataFrame, date_col: str = "week_start_date") -> pd.DataFrame:
    """
    粗略构造“是否为节假日周”的标记（近似算法，与训练阶段保持一致即可）
    """
    cn_holidays = set()
    years = sorted({pd.to_datetime(d).year for d in df[date_col]})

    for y in years:
        approx = [
            "%d-01-01" % y,  # 元旦
            "%d-02-10" % y,  # 春节（近似）
            "%d-04-05" % y,  # 清明
            "%d-05-01" % y,  # 劳动节
            "%d-06-10" % y,  # 端午（近似）
            "%d-09-21" % y,  # 中秋（近似）
            "%d-10-01" % y,  # 国庆
        ]
        for d_str in approx:
            try:
                base = pd.to_datetime(d_str)
                for k in range(-3, 4):
                    cn_holidays.add(base + pd.Timedelta(days=k))
            except Exception:
                pass

    d0 = df[[date_col]].copy()
    d0["is_holiday_week"] = d0[date_col].apply(
        lambda x: int(any((x + pd.Timedelta(days=k)) in cn_holidays for k in range(7)))
    )
    return df.merge(d0[[date_col, "is_holiday_week"]], on=date_col, how="left")


def add_week_level_extras(df_week: pd.DataFrame) -> pd.DataFrame:
    """
    额外的周级特征：
    - weeks_since_last_order：距离上次下单周数
    - is_month_end_week / is_quarter_end_week：月末/季末周
    - qty_exp_mean / qty_exp_median：扩展均值/中位数
    - qty_rm52 / qty_rm52_med：52 周滚动均值/中位数
    """
    df = df_week.sort_values(["customer_name", "product_name", "week_start_date"]).copy()

    # 距离上次下单周数
    def _weeks_since_last_order(s: pd.Series) -> pd.Series:
        idx = np.arange(len(s))
        nz_idx = np.where(s.values > 0, idx, np.nan)
        last_idx = pd.Series(nz_idx).ffill().values
        out = idx - last_idx
        return pd.Series(out, index=s.index).fillna(1e6)  # 从未下单过给一个大值

    df["weeks_since_last_order"] = df.groupby(["customer_name", "product_name"])["qty"].transform(
        _weeks_since_last_order
    )

    # 月末/季末标记（基于周结束日）
    week_end = df["week_start_date"] + pd.Timedelta(days=6)
    df["is_month_end_week"] = week_end.dt.is_month_end.astype(int)
    df["is_quarter_end_week"] = week_end.dt.is_quarter_end.astype(int)

    # 长期统计
    df["qty_exp_mean"] = df.groupby(["customer_name", "product_name"])["qty"].transform(
        lambda s: s.expanding().mean()
    )
    df["qty_exp_median"] = df.groupby(["customer_name", "product_name"])["qty"].transform(
        lambda s: s.expanding().median()
    )
    df["qty_rm52"] = df.groupby(["customer_name", "product_name"])["qty"].transform(
        lambda s: s.rolling(52, min_periods=8).mean()
    )
    df["qty_rm52_med"] = df.groupby(["customer_name", "product_name"])["qty"].transform(
        lambda s: s.rolling(52, min_periods=8).median()
    )

    return df


def add_lag_roll_features(
    df: pd.DataFrame,
    group_cols: Tuple[str, str] = ("customer_name", "product_name"),
    target_col: str = "qty",
    lags: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    rolls: Tuple[int, ...] = (4, 8)
) -> pd.DataFrame:
    """
    为 qty 增加滞后和滚动均值特征：
    - qty_lag1 ... qty_lagL
    - qty_rm4, qty_rm8
    """
    df = df.sort_values(list(group_cols) + ["week_start_date"]).copy()
    g = df.groupby(list(group_cols))[target_col]

    for l in lags:
        df["%s_lag%d" % (target_col, l)] = g.shift(l)

    for r in rolls:
        df["%s_rm%d" % (target_col, r)] = g.transform(lambda s: s.rolling(r, min_periods=1).mean())

    return df


def make_supervised_dataset(
    feat: pd.DataFrame,
    group_cols: Tuple[str, str] = ("customer_name", "product_name"),
    target_col: str = "qty"
) -> pd.DataFrame:
    """
    将特征表转换为监督学习数据：
    - 每一行是“本周特征” → “下周目标 y_true_next”
    - is_active_next：下周是否有下单（>0）
    """
    feat = feat.sort_values(list(group_cols) + ["week_start_date"]).copy()
    feat["y_true_next"] = feat.groupby(list(group_cols))[target_col].shift(-1)
    feat["is_active_next"] = (feat["y_true_next"] > 0).astype(int)
    # 真实训练时会丢弃 y_true_next 为 NA 的行
    return feat.dropna(subset=["y_true_next"]).copy()


# ============================================================
# 三、模型载入 & 特征签名对齐
# ============================================================

def load_model_artifacts(paths: Paths, product_name: str):
    """
    从模型目录加载指定产品的 LightGBM 模型和特征列表。

    约定文件名：
        outputs/models/FDY_twostage_lgbm.pkl
        outputs/models/POY_twostage_lgbm.pkl

    文件内容约定为一个 dict，例如：
        {
            "reg": <LGBMRegressor>,
            "cls": <LGBMClassifier 或 None>,
            "feat_cols": [...特征名列表...]
        }
    """
    model_dir = Path(paths.model_dir)
    model_path = model_dir / ("%s_twostage_lgbm.pkl" % product_name)

    if not model_path.exists():
        raise FileNotFoundError("未找到模型文件：%s" % str(model_path))

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    reg = None
    cls = None
    feat_cols = None

    if isinstance(bundle, dict):
        reg = bundle.get("reg") or bundle.get("regressor") or bundle.get("model")
        cls = bundle.get("cls") or bundle.get("classifier")
        feat_cols = bundle.get("feat_cols") or bundle.get("feature_names")
    else:
        # 退化情况：直接存了回归模型
        reg = bundle
        cls = None
        feat_cols = None

    if reg is None:
        raise RuntimeError("模型文件 %s 中未找到回归模型 reg" % str(model_path))

    if feat_cols is None:
        # 尝试从模型自带属性中恢复
        if hasattr(reg, "feature_name_"):
            feat_cols = list(reg.feature_name_)
        elif hasattr(reg, "feature_names_in_"):
            feat_cols = list(reg.feature_names_in_)
        else:
            raise RuntimeError("无法从模型中恢复特征名列表 feat_cols，请检查训练时的保存逻辑。")

    feat_cols = [str(c) for c in feat_cols]
    return reg, cls, feat_cols


def ensure_feature_signature(df_feats: pd.DataFrame, feat_cols: List[str]) -> pd.DataFrame:
    """
    确保 df_feats 至少包含模型训练时使用的所有特征列：
    - 对缺失特征列补 0
    - 按 feat_cols 的顺序重新排列
    返回：只包含 feat_cols 的 DataFrame
    """
    df = df_feats.copy()

    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0

    # 丢弃模型不需要的多余列
    df = df[feat_cols]

    # 确保都是数值类型
    for c in feat_cols:
        if not np.issubdtype(df[c].dtype, np.number):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    return df


# ============================================================
# 四、多周递推预测（真实线上用）
# ============================================================

def _build_features_for_series(series_df: pd.DataFrame) -> pd.DataFrame:
    """
    针对“单个客户×托盘类型”的完整时间序列，构造所有周级特征（与训练阶段口径一致）。
    只使用列：
        customer_name, product_name, week_start_date, qty
    """
    df = series_df.copy()
    df["week_start_date"] = pd.to_datetime(df["week_start_date"]).dt.to_period("W-MON").dt.start_time
    df = df.sort_values(["customer_name", "product_name", "week_start_date"]).reset_index(drop=True)

    # 日历特征
    df["weekofyear"] = df["week_start_date"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_start_date"].dt.month.astype(int)
    df["quarter"] = df["week_start_date"].dt.quarter.astype(int)

    # 节假日周
    df = build_cn_holiday_flags(df, "week_start_date")

    # 周级额外特征（距离上次下单、月末/季末、长期均值等）
    df = add_week_level_extras(df)

    # 滞后 & 滚动特征
    df = add_lag_roll_features(df)

    return df


def forecast_next_weeks(
    paths: Paths,
    product_name: str,
    customer_name: str,
    horizon_weeks: int = 8,
    weekly_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    递推多周预测（关闭分类闸门）：

    输入：
        - paths：路径配置
        - product_name：托盘类型（POY / FDY）
        - customer_name：客户名称（需在白名单中）
        - horizon_weeks：向后预测的周数
        - weekly_df：可选，已经加载好的历史周数据（否则内部 reload）

    输出：
        DataFrame:
            customer_name, product_name, week_start_date, y_pred
            （week_start_date 为对应预测周的周一日期）
    """
    # 载入模型
    reg, cls, feat_cols = load_model_artifacts(paths, product_name)

    # 加载/过滤历史周数据
    if weekly_df is None:
        weekly_df = reload_weekly_orders(paths)

    weekly_df = weekly_df.copy()
    weekly_df["customer_name"] = weekly_df["customer_name"].astype(str).str.strip()
    weekly_df["product_name"] = weekly_df["product_name"].astype(str).str.strip()

    mask = (
        (weekly_df["customer_name"] == str(customer_name).strip())
        & (weekly_df["product_name"] == str(product_name).strip())
    )
    series = weekly_df.loc[mask, ["customer_name", "product_name", "week_start_date", "qty"]].copy()
    if series.empty:
        raise ValueError("历史周数据中不存在该客户×托盘类型：%s / %s" % (customer_name, product_name))

    series["week_start_date"] = pd.to_datetime(series["week_start_date"]).dt.to_period("W-MON").dt.start_time
    series = series.sort_values("week_start_date").reset_index(drop=True)

    preds = []

    # 递推多步：
    # 每一步：
    #   1) 在当前“已知 + 已预测”序列基础上，追加一个“占位未来周”的行
    #   2) 对扩展后的序列构造特征，转成监督数据 sup
    #   3) sup 的最后一行特征，对应“当前最后一个真实周”的特征，用 reg 预测下一周
    #   4) 把预测值写回真正的 series（作为下一步递推时的 qty）
    current_series = series.copy()

    for step in range(horizon_weeks):
        # 当前最后一个真实/预测周
        last_week = current_series["week_start_date"].max()
        next_week = last_week + pd.Timedelta(days=7)

        # 构造临时扩展序列（占位下一周，用于构造 shift(-1) 监督目标）
        placeholder = pd.DataFrame(
            [{
                "customer_name": customer_name,
                "product_name": product_name,
                "week_start_date": next_week,
                "qty": 0.0
            }]
        )
        series_ext = pd.concat([current_series, placeholder], ignore_index=True)

        # 构造特征
        feat_ext = _build_features_for_series(series_ext)

        # 生成监督数据（这里 y_true_next 只是个占位，不会用到）
        sup_ext = make_supervised_dataset(feat_ext)

        if sup_ext.empty:
            raise RuntimeError("监督数据为空，历史长度不足，无法进行多步递推预测。")

        # 使用最后一行（对应 last_week）的特征进行 1 步预测
        X_last = ensure_feature_signature(sup_ext, feat_cols).iloc[[-1]].values
        y_hat = float(reg.predict(X_last)[0])
        if y_hat < 0:
            y_hat = 0.0

        # 保存预测结果
        preds.append(
            {
                "customer_name": customer_name,
                "product_name": product_name,
                "week_start_date": next_week,
                "y_pred": y_hat,
            }
        )

        # 把预测周加入当前系列，用于下一步递推
        new_row = pd.DataFrame(
            [{
                "customer_name": customer_name,
                "product_name": product_name,
                "week_start_date": next_week,
                "qty": y_hat,
            }]
        )
        current_series = pd.concat([current_series, new_row], ignore_index=True)

    pred_df = pd.DataFrame(preds)
    # 为显示方便，也可以保留 datetime，不转 date
    # pred_df["week_start_date"] = pred_df["week_start_date"].dt.date
    return pred_df


# ============================================================
# 五、网页端：记忆上次选择
# ============================================================

def load_last_selection(paths: Paths) -> Tuple[Optional[str], Optional[str]]:
    """
    读取上次在网页端选择的产品和客户（若无则返回 (None, None)）
    """
    p = Path(paths.last_selection_json)
    if not p.exists():
        return None, None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("product_name"), data.get("customer_name")
    except Exception:
        return None, None


def save_last_selection(paths: Paths, product_name: str, customer_name: str) -> None:
    """
    保存本次在网页端选择的产品和客户，便于下次打开时自动回填。
    """
    p = Path(paths.last_selection_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product_name": product_name,
        "customer_name": customer_name,
    }
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
