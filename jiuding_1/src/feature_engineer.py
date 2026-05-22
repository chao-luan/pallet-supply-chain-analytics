import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Set

# ---- 节假日（若环境无 holidays 包，自动降级） ----
def _holiday_cn(years: List[int]) -> Set[pd.Timestamp]:
    try:
        import holidays
        h = holidays.country_holidays("CN", years=list(years))
        return set(pd.to_datetime(list(h.keys())).to_period("D").to_timestamp())
    except Exception:
        # 降级：不给节假日特征
        return set()

def build_time_features(
    weekly_orders: pd.DataFrame,
    io_features: Optional[pd.DataFrame] = None,
    static_features: Optional[pd.DataFrame] = None,   # 兼容占位
    holiday_country: str = "CN",
    min_year: int = 2018,
    max_year: int = 2026,
    # —— 宏观指数及派生 ——
    macro_df: Optional[pd.DataFrame] = None,
    macro_lags: Tuple[int, ...] = (1, 2, 4, 8),
    macro_return_windows: Tuple[int, ...] = (1, 4, 12),
) -> pd.DataFrame:
    """
    输入:
      weekly_orders: [customer_name, product_name, week_start_date, weekly_outbound_total]
      io_features:   可选 [customer_name, week_start_date, inbound_total, outbound_total]
      macro_df:      可选 [week_start_date, pta_index, meg_index]
    输出:
      加入了日历/节假日、(可选)IO、目标滞后/滑窗、(可选)宏观 的特征表
    """
    df = weekly_orders.copy()
    df["week_start_date"] = pd.to_datetime(df["week_start_date"])
    df = df.sort_values(["customer_name","product_name","week_start_date"])

    # —— 日历/节假日 ——
    dt = df["week_start_date"]
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["year"] = dt.dt.year

    cn_holidays = _holiday_cn(list(range(min_year, max_year+1)))
    df["has_holiday_week"] = df["week_start_date"].isin(list(cn_holidays)).astype(int)

    # —— 合并 IO 特征 ——
    if io_features is not None and not io_features.empty:
        df = df.merge(io_features, on=["customer_name","week_start_date"], how="left")
    else:
        df["inbound_total"] = 0.0
        df["outbound_total"] = 0.0

    # —— 目标滞后与滑窗（按客户×产品） ——
    df = df.sort_values(["customer_name","product_name","week_start_date"])
    g = df.groupby(["customer_name","product_name"], group_keys=False)

    for lag in (1, 2, 3, 4, 6, 8):
        df[f"y_lag_{lag}"] = g["weekly_outbound_total"].shift(lag)

    for win in (2, 4, 8, 12):
        df[f"y_roll_mean_{win}"] = g["weekly_outbound_total"].shift(1).rolling(win).mean()
        df[f"y_roll_std_{win}"]  = g["weekly_outbound_total"].shift(1).rolling(win).std()

    # —— 宏观特征 ——
    if macro_df is not None and not macro_df.empty:
        m = macro_df.copy().sort_values("week_start_date")
        # log1p
        m["pta_log1p"] = np.log1p(m["pta_index"])
        m["meg_log1p"] = np.log1p(m["meg_index"])
        # 滞后
        for k in macro_lags:
            m[f"pta_lag_{k}"] = m["pta_index"].shift(k)
            m[f"meg_lag_{k}"] = m["meg_index"].shift(k)
        # 环比
        for w in macro_return_windows:
            m[f"pta_ret_w{w}"] = m["pta_index"].pct_change(w)
            m[f"meg_ret_w{w}"] = m["meg_index"].pct_change(w)
        df = df.merge(m, on="week_start_date", how="left")
    else:
        # 若无宏观，填充空列以保证特征一致性（可选，不填也行）
        pass

    return df

def make_supervised_dataset(
    feat_df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    horizon: int = 1,
    lags: Tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    roll_windows: Tuple[int, ...] = (2, 4, 8, 12),
) -> pd.DataFrame:
    """
    将特征表转为监督学习样本：
      - target_next = 下一周目标
      - has_order_next = 1/0（二分类标签）
      - 丢弃末尾无法得到 target_next 的行、以及因滞后/滑窗导致的前几行 NaN
    """
    df = feat_df.copy().sort_values(group_cols + ["week_start_date"])
    g = df.groupby(group_cols, group_keys=False)

    df["target_next"] = g[target_col].shift(-horizon)
    df["has_order_next"] = (df["target_next"] > 0).astype(int)

    # 需要的特征列集合（滞后/滑窗）
    need_cols = [f"y_lag_{k}" for k in lags] + \
                [f"y_roll_mean_{w}" for w in roll_windows] + \
                [f"y_roll_std_{w}"  for w in roll_windows]

    # 只保留这些列存在的行（避免 NaN）
    keep = df.dropna(subset=need_cols + ["target_next"]).copy()
    return keep.reset_index(drop=True)
