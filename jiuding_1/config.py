from dataclasses import dataclass
from typing import Tuple

@dataclass
class DBConfig:
    # —— 数据库连接信息 ——
    host: str = "YOUR_DB_HOST"
    port: int = 3306
    user: str = "YOUR_DB_USER"
    password: str = "YOUR_DB_PASSWORD"

    # 订单表所在库
    database_orders: str = "share_pallet_YOUR_DB_USER"
    # 入/出库表所在库（可选）
    database_ops: str = "YOUR_OPS_DATABASE"

@dataclass
class Paths:
    # 入模白名单（客户×产品）
    eligibility_excel: str = "data/customer_product_weekly_coverage_v2.xlsx"
    # 订单周聚合缓存（可选）
    weekly_cache: str = "data/branch_customer_order_weekly.csv"

    # —— 直接接入你提供的价格指数 ——
    macro_path: str = "data/价格指数.xlsx"

    outputs_dir: str = "outputs"
    model_dir: str = "outputs/models"
    metrics_dir: str = "outputs/metrics"
    predictions_dir: str = "outputs/predictions"

    last_selection_json: str = "outputs/ui_last_selection.json"

@dataclass
class TrainConfig:
    # 入/出库特征是否启用（默认关闭，避免列名不一致）
    use_io_features: bool = False

    # —— 启用 PTA/MEG 宏观特征 ——
    use_macro: bool = True
    macro_lags: Tuple[int, ...] = (1, 2, 4, 8)        # 周滞后
    macro_return_windows: Tuple[int, ...] = (1, 4, 12) # 周环比窗口

    # 留作验证的周数
    test_weeks: int = 8
    random_state: int = 2024

    # 目标的滞后/滑窗（已在特征工程中使用）
    lag_weeks: Tuple[int, ...] = (1, 2, 3, 4, 6, 8)
    rolling_windows: Tuple[int, ...] = (2, 4, 8, 12)
