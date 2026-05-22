# -*- coding: utf-8 -*-
"""
app.py

功能一：客户托盘需求预测 - Streamlit 网页端
"""

import streamlit as st
import pandas as pd

from forecast_utils import (
    Paths,
    DBConfig,
    read_whitelist,
    list_products,
    list_customers_by_product,
    reload_weekly_orders,
    forecast_next_weeks,
    load_last_selection,
    save_last_selection,
)

# ----------------------------------------------------------
# 初始化配置
# ----------------------------------------------------------
paths = Paths()
db = DBConfig()  # 目前 reload_weekly_orders 默认不使用 DB，但保留参数以便以后拓展

st.set_page_config(page_title="客户托盘需求预测", layout="wide")
st.title("功能一：客户托盘需求预测")

st.markdown("—— 选择托盘类型与客户，系统将基于历史周数据和 LightGBM 模型，递推预测未来若干周的托盘需求量。")

# ----------------------------------------------------------
# 左侧：选择产品 + 客户 + 预测周数
# ----------------------------------------------------------
with st.sidebar:
    st.header("预测配置")

    # 1. 白名单中可选产品
    try:
        products = list_products(paths)
    except Exception as e:
        st.error("读取白名单失败：%s" % e)
        st.stop()

    if not products:
        st.error("白名单中没有任何托盘类型，请检查 customer_product_weekly_coverage_v2.xlsx。")
        st.stop()

    last_prod, last_cust = load_last_selection(paths)

    # 选产品
    if last_prod in products:
        prod_index = products.index(last_prod)
    else:
        prod_index = 0
    product_name = st.selectbox("托盘类型", options=products, index=prod_index)

    # 选客户（依赖当前产品）
    try:
        customers = list_customers_by_product(paths, product_name)
    except Exception as e:
        st.error("读取客户列表失败：%s" % e)
        st.stop()

    if not customers:
        st.warning("白名单中未找到任何属于 %s 的客户。" % product_name)
        st.stop()

    if last_cust in customers and last_prod == product_name:
        cust_index = customers.index(last_cust)
    else:
        cust_index = 0
    customer_name = st.selectbox("客户名称", options=customers, index=cust_index)

    # 预测周数
    horizon_weeks = st.slider("预测周数", min_value=1, max_value=12, value=8, step=1)

    run_button = st.button("开始预测")

# ----------------------------------------------------------
# 中间 / 右侧：展示历史 + 预测结果
# ----------------------------------------------------------
if run_button:
    try:
        # 加载历史周数据
        weekly_df = reload_weekly_orders(paths, db)

        # 过滤当前客户×产品历史，并展示
        mask = (
            (weekly_df["product_name"].astype(str).str.strip() == str(product_name).strip())
            & (weekly_df["customer_name"].astype(str).str.strip() == str(customer_name).strip())
        )
        hist = weekly_df.loc[mask].copy().sort_values("week_start_date")

        if hist.empty:
            st.error("历史数据中不存在该客户×托盘类型：%s / %s" % (customer_name, product_name))
            st.stop()

        # 预测
        pred_df = forecast_next_weeks(
            paths=paths,
            product_name=product_name,
            customer_name=customer_name,
            horizon_weeks=horizon_weeks,
            weekly_df=weekly_df,
        )

        # 记住本次选择
        save_last_selection(paths, product_name, customer_name)

        st.success("预测完成！")

        # ---------------- 历史 + 预测曲线 ----------------
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("历史托盘需求与未来预测（周维度）")

            # 历史数据只保留需要的列
            hist_plot = hist[["week_start_date", "qty"]].copy()
            hist_plot = hist_plot.sort_values("week_start_date")
            hist_plot = hist_plot.set_index("week_start_date")

            # 预测数据：重命名列以便拼接
            pred_plot = pred_df[["week_start_date", "y_pred"]].copy()
            pred_plot = pred_plot.set_index("week_start_date")
            pred_plot = pred_plot.rename(columns={"y_pred": "forecast"})

            # 合并
            combined = hist_plot.rename(columns={"qty": "history"}).join(pred_plot, how="outer")

            st.line_chart(combined)

        with col2:
            st.subheader("未来 %d 周预测明细" % horizon_weeks)
            # 显示预测 DataFrame
            show_df = pred_df.copy()
            show_df["week_start_date"] = show_df["week_start_date"].dt.strftime("%Y-%m-%d")
            show_df["y_pred"] = show_df["y_pred"].round(2)
            st.dataframe(show_df[["week_start_date", "y_pred"]].rename(columns={
                "week_start_date": "预测周起始日（周一）",
                "y_pred": "预测托盘数",
            }))

    except Exception as e:
        st.error("预测失败：%s" % e)
else:
    st.info("在左侧选择托盘类型、客户和预测周数，然后点击“开始预测”。")
