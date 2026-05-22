# -*- coding: utf-8 -*-
"""
test_api.py - 模拟调用 API
"""
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

# ==========================================
# 1. 构造数据 (模拟传过来的历史数据)
# ==========================================
print("🛠️ 正在构造测试数据...")
history = []
base_date = datetime(2025, 10, 1)

# 模拟 90 天的 POY 销量数据
for i in range(90):
    curr = base_date + timedelta(days=i)
    # 模拟业务逻辑：周末没单(0)，工作日随机(500-2000)
    qty = 0 if curr.weekday() >= 5 else np.random.randint(500, 2000)

    history.append({
        "date": curr.strftime("%Y-%m-%d"),
        "qty": float(qty),
        "order_count": 1 if qty > 0 else 0
    })

# ==========================================
# 2. 准备请求包 (Payload)
# ==========================================
payload = {
    "product_name": "POY",  # 测试 POY 产品
    "forecast_days": 7,  # 预测未来 7 天
    "history_data": history
}

# ==========================================
# 3. 发送请求
# ==========================================
url = "http://localhost:8000/predict"
print(f"📡 发送请求到: {url}")

try:
    # 发送 POST 请求
    resp = requests.post(url, json=payload)

    if resp.status_code == 200:
        data = resp.json()
        print("\n✅ API 调用成功！")
        print(f"产品: {data['product']}")
        print(f"服务端使用的 Bias 系数: {data['bias_factor']}")
        print("-" * 30)
        print("📅 预测结果:")
        for item in data['forecast']:
            print(f"  {item['date']}: {item['pred_qty']} 托盘")

        print("\n✨ 测试通过！")
    else:
        print(f"\n❌ API 报错: {resp.status_code}")
        print("错误详情:", resp.text)

except Exception as e:
    print(f"\n❌ 连接失败: {e}")
    print("请检查: 你的 main.py 窗口是不是关掉了？")