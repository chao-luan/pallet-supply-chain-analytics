# -*- coding: utf-8 -*-
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

CUR_DIR = Path(__file__).resolve().parent
PROJ_DIR = CUR_DIR.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

try:
    from config import Paths, DBConfig
except Exception:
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
        whitelist_excel: str = "data/customer_product_weekly_coverage_v2.xlsx"
        weekly_orders_excel: str = "data/branch_customer_order_weekly.xlsx"

def _norm_product(x: str) -> str:
    s = str(x).upper()
    if "POY" in s: return "POY"
    if "FDY" in s: return "FDY"
    return s.strip()

def _norm_customer(x: str) -> str:
    return str(x).strip()

def _pick_col(df: pd.DataFrame, *cands) -> Optional[str]:
    cmap = {str(c).lower().strip(): c for c in df.columns}
    for k in cands:
        if k in cmap:
            return cmap[k]
    return None

def _align_to_monday(df: pd.DataFrame, col: str = "week_start_date") -> pd.DataFrame:
    s = pd.to_datetime(df[col], errors="coerce")
    df[col] = (s - pd.to_timedelta(s.dt.weekday % 7, unit="D")).dt.normalize()
    return df

def read_orders_weekly(db_config: Optional[DBConfig] = None,
                       whitelist_pairs: Optional[pd.DataFrame] = None,
                       local_path: Optional[str] = None) -> pd.DataFrame:
    candidates = []
    if local_path: candidates.append(local_path)
    candidates += [
        "data/branch_customer_order_weekly.xlsx",
        str(PROJ_DIR / "data/branch_customer_order_weekly.xlsx"),
        "branch_customer_order_weekly.xlsx"
    ]
    file = next((c for c in candidates if Path(c).exists()), None)
    if file is None:
        print("❌ 未找到本地周表（data/branch_customer_order_weekly.xlsx）。")
        return pd.DataFrame(columns=["customer_name","product_name","week_start_date","qty"])

    df = pd.read_excel(file)

    c_cust = _pick_col(df, "customer_name", "客户名称")
    c_prod = _pick_col(df, "product_name", "托盘类型", "type_name", "product")
    c_week = _pick_col(df, "week_start_date", "周起始日", "week", "date")
    c_qty  = _pick_col(df, "qty", "weekly_outbound_total", "weekly_total", "outbound_qty", "out_qty",
                       "total_pallets", "pallets", "托盘量", "order_qty", "sum_qty", "数量")
    need = [c_cust, c_prod, c_week, c_qty]
    if any(x is None for x in need):
        raise ValueError("周表缺少必要列，现有列：" + str(df.columns.tolist()))

    df = df.rename(columns={c_cust:"customer_name", c_prod:"product_name", c_week:"week_start_date", c_qty:"qty"})
    df["customer_name"] = df["customer_name"].map(_norm_customer)
    df["product_name"] = df["product_name"].map(_norm_product)
    df["week_start_date"] = pd.to_datetime(df["week_start_date"], errors="coerce")
    df = _align_to_monday(df, "week_start_date")
    df = df.dropna(subset=["week_start_date"])
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)

    df = (df.groupby(["customer_name","product_name","week_start_date"], as_index=False)
            .agg(qty=("qty","sum")))

    if whitelist_pairs is not None and not whitelist_pairs.empty:
        wl = whitelist_pairs.copy()
        wl["customer_name"] = wl["customer_name"].map(_norm_customer)
        wl["product_name"] = wl["product_name"].map(_norm_product)
        df = df.merge(wl, on=["customer_name","product_name"], how="inner")

    return df

def read_branch_orders_weekly(db_config: Optional[DBConfig] = None,
                              whitelist_pairs: Optional[pd.DataFrame] = None,
                              local_path: Optional[str] = None) -> pd.DataFrame:
    return read_orders_weekly(db_config=db_config, whitelist_pairs=whitelist_pairs, local_path=local_path)

# 可选：运维特征（若没有本地日表则返回空）
def _try_read_local_ops_daily() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    cand_in = ["data/t_inbound_daily_job.xlsx", str(PROJ_DIR / "data/t_inbound_daily_job.xlsx"), "t_inbound_daily_job.xlsx"]
    cand_out = ["data/t_outbound_daily_job.xlsx", str(PROJ_DIR / "data/t_outbound_daily_job.xlsx"), "t_outbound_daily_job.xlsx"]
    f_in = next((c for c in cand_in if Path(c).exists()), None)
    f_out = next((c for c in cand_out if Path(c).exists()), None)
    df_in = pd.read_excel(f_in) if f_in else None
    df_out = pd.read_excel(f_out) if f_out else None

    def _check(df, time_cols, qty_cols, name_keys, type_key):
        if df is None: return None
        has_time = any(tc in [str(c).lower().strip() for c in df.columns] for tc in time_cols)
        has_qty  = any(qc in [str(c).lower().strip() for c in df.columns] for qc in qty_cols)
        has_name = any(any(k in str(c) for k in name_keys) for c in df.columns)
        has_type = any(type_key == str(c).lower().strip() for c in df.columns)
        return df if (has_time and has_qty and has_name and has_type) else None

    df_in = _check(df_in, ["inbound_time","入库时间"], ["inbound_quantity","入库数"], ["customer_name","客户名称"], "inbound_type")
    df_out = _check(df_out, ["outbound_time","出库时间"], ["outbound_quantity","出库数"], ["customer_name","客户名称"], "outbound_type")
    return df_in, df_out

def read_ops_features_weekly(db: DBConfig,
                             whitelist_pairs: pd.DataFrame,
                             date_min: pd.Timestamp,
                             date_max: pd.Timestamp) -> pd.DataFrame:
    df_in, df_out = _try_read_local_ops_daily()
    if df_in is None and df_out is None:
        return pd.DataFrame()

    def _std_name_col(df: pd.DataFrame) -> Optional[str]:
        cmap = {str(c).lower().strip(): c for c in df.columns}
        name_col = cmap.get("customer_name", None)
        if name_col is None:
            name_col = next((c for c in df.columns if "客户名称" in str(c)), None)
        return name_col

    ops = []
    if df_in is not None:
        name_col = _std_name_col(df_in)
        t_col = next((c for c in df_in.columns if str(c).lower().strip() in ("inbound_time","入库时间")), None)
        q_col = next((c for c in df_in.columns if str(c).lower().strip() in ("inbound_quantity",)), None)
        ty_col = next((c for c in df_in.columns if str(c).lower().strip() in ("inbound_type",)), None)
        if name_col and t_col and q_col and ty_col:
            d = df_in[df_in[ty_col] == 3].copy()
            d["customer_name"] = d[name_col].astype(str).str.strip()
            d["op_time"] = pd.to_datetime(d[t_col], errors="coerce")
            d = d.dropna(subset=["op_time"])
            d["week_start_date"] = d["op_time"]
            d = _align_to_monday(d, "week_start_date")
            d["inbound_quantity"] = pd.to_numeric(d[q_col], errors="coerce").fillna(0)
            g = (d.groupby(["customer_name","week_start_date"], as_index=False)
                   .agg(inbound_qty_weekly=("inbound_quantity","sum"),
                        inbound_cnt_week=("op_time","count"),
                        inbound_last_time=("op_time","max")))
            g["customer_name"] = g["customer_name"].map(_norm_customer)
            g["inbound_last_days_since_week_start"] = (g["inbound_last_time"] - g["week_start_date"]).dt.days
            g = g.drop(columns=["inbound_last_time"])
            ops.append(g)

    if df_out is not None:
        name_col = _std_name_col(df_out)
        t_col = next((c for c in df_out.columns if str(c).lower().strip() in ("outbound_time","出库时间")), None)
        q_col = next((c for c in df_out.columns if str(c).lower().strip() in ("outbound_quantity",)), None)
        ty_col = next((c for c in df_out.columns if str(c).lower().strip() in ("outbound_type",)), None)
        if name_col and t_col and q_col and ty_col:
            d = df_out[df_out[ty_col] == 3].copy()
            d["customer_name"] = d[name_col].astype(str).str.strip()
            d["op_time"] = pd.to_datetime(d[t_col], errors="coerce")
            d = d.dropna(subset=["op_time"])
            d["week_start_date"] = d["op_time"]
            d = _align_to_monday(d, "week_start_date")
            d["outbound_quantity"] = pd.to_numeric(d[q_col], errors="coerce").fillna(0)
            g = (d.groupby(["customer_name","week_start_date"], as_index=False)
                   .agg(outbound_qty_weekly=("outbound_quantity","sum"),
                        outbound_cnt_week=("op_time","count"),
                        outbound_last_time=("op_time","max")))
            g["customer_name"] = g["customer_name"].map(_norm_customer)
            g["outbound_last_days_since_week_start"] = (g["outbound_last_time"] - g["week_start_date"]).dt.days
            g = g.drop(columns=["outbound_last_time"])
            ops.append(g)

    if not ops:
        return pd.DataFrame()

    feat = ops[0]
    for k in ops[1:]:
        feat = feat.merge(k, on=["customer_name","week_start_date"], how="outer")

    feat = feat[(feat["week_start_date"] >= pd.to_datetime(date_min)) &
                (feat["week_start_date"] <= pd.to_datetime(date_max))].copy()

    for c in ["inbound_qty_weekly","outbound_qty_weekly","inbound_cnt_week","outbound_cnt_week",
              "inbound_last_days_since_week_start","outbound_last_days_since_week_start"]:
        if c in feat.columns:
            feat[c] = pd.to_numeric(feat[c], errors="coerce").fillna(0)

    return feat
