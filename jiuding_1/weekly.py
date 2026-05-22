import pandas as pd
import os

file_path = 'branch_customer_order.xlsx'  # 请确保路径正确

df = None
read_success = False

# 1. 定义我们要尝试的编码列表
encodings_to_try = ['utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'cp936', 'big5', 'latin1']

print(f"正在尝试读取文件: {file_path}")

# 2. 循环尝试各种编码
for encoding in encodings_to_try:
    try:
        print(f"尝试编码: {encoding} ...", end=" ")
        # encoding_errors='ignore' 会忽略无法解码的脏字符，防止程序崩溃
        df = pd.read_csv(file_path, encoding=encoding, encoding_errors='ignore')
        print("成功！")
        read_success = True
        break
    except Exception as e:
        print(f"失败 ({e})")

# 3. 如果上面的文本编码都失败了，尝试作为 Excel 读取
if not read_success:
    print("\nCSV 读取失败，正在尝试作为 Excel (xlsx) 读取...")
    try:
        # 即使后缀是 .csv，如果是 Excel 格式，read_excel 也能读取（需指定 engine）
        df = pd.read_excel(file_path)
        print("成功作为 Excel 读取！")
        read_success = True
    except Exception as e:
        print(f"Excel 读取也失败: {e}")

# 4. 如果读取成功，继续执行后面的逻辑
if read_success and df is not None:
    print(f"成功读取数据，共 {len(df)} 行。")

    # --- 以下是原本的处理逻辑 ---
    df['order_time'] = pd.to_datetime(df['order_time'])

    # 计算每周的“周一”日期
    df['week_start_date'] = df['order_time'].dt.normalize() - pd.to_timedelta(df['order_time'].dt.dayofweek, unit='d')

    # 聚合
    agg_df = df.groupby(['week_start_date', 'customer_name']).agg({
        'outbound_num': 'sum',
        'freight': 'sum',
        'order_id': 'count'
    }).rename(columns={'order_id': 'order_count'}).reset_index()

    # 排序
    agg_df = agg_df.sort_values(['week_start_date', 'customer_name'])

    # 保存结果
    output_file = 'weekly_customer_aggregation.csv'
    agg_df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print(f"处理完成！文件已保存为: {output_file}")
    print(agg_df.head())

else:
    print("\n严重错误：无法读取文件，请检查文件是否损坏或格式不正确。")