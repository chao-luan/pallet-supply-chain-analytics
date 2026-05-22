import pandas as pd

# 1. 读 Excel（路径按你的实际位置改）
file_path = r"LOCAL_PATH_REDACTED"

df = pd.read_excel(file_path)

print("表头列：", list(df.columns))

# 2. 如果列名是“会员ID”，就用这个；否则把 '会员ID' 改成实际列名
col = "会员ID"  # 比如有可能叫 “会员_Id” 或 “会员id”，看上面那行打印出来的结果

# 3. 统计每个会员ID的记录数
cnt = df.groupby(col).size().reset_index(name="record_count")

# 4. 打印前几十行看看
print(cnt.head(50))

# 5. 导出到 Excel，方便你发给甲方或自己分析
out_path = r"LOCAL_PATH_REDACTED"
cnt.to_excel(out_path, index=False)
print("已导出：", out_path)
