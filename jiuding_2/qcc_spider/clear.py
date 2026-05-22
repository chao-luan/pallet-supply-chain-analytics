import pandas as pd
import pymysql

# 数据库连接配置
DB_CONFIG = {
    "host": "YOUR_DB_HOST",
    "port": 3306,
    "user": "YOUR_DB_USER",
    "password": "YOUR_DB_PASSWORD",
    "database": "share_pallet_YOUR_DB_USER",
    "charset": "utf8mb4"
}

# 建立数据库连接
conn = pymysql.connect(**DB_CONFIG)

# === 处理 user_info 表 ===
user_info = pd.read_sql("SELECT * FROM user_info", conn)
user_info_need = user_info[user_info["status"] == "正常"]
user_info_rest = user_info[user_info["status"] != "正常"]

# === 合并需要爬的公司 ===
need_all = pd.concat([user_info_need], ignore_index=True)

# 同时按 company_id 和 company_name 去重
if {"company_id", "company_name"}.issubset(need_all.columns):
    need_all = need_all.drop_duplicates(subset=["company_id", "company_name"])

# === 合并其他状态的公司 ===
rest_all = pd.concat([user_info_rest], ignore_index=True)

if {"company_id", "company_name"}.issubset(rest_all.columns):
    rest_all = rest_all.drop_duplicates(subset=["company_id", "company_name"])

# === 保存结果 ===
need_all.to_csv("need.csv", index=False, encoding="utf-8-sig")
rest_all.to_csv("rest.csv", index=False, encoding="utf-8-sig")

print(f"需要爬 {len(need_all)} 条，公司名单已保存到 need.csv")
print(f"不需要爬 {len(rest_all)} 条，公司名单已保存到 rest.csv")

# 关闭连接
conn.close()
