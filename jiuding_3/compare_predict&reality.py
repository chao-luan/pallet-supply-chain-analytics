import pandas as pd
import numpy as np
import pymysql
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta

# 设置pandas显示参数
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)


class ModelEvaluator:
    def __init__(self):
        self.predictions_df = None
        self.actual_df = None
        self.comparison_df = None
        self.metrics = {}
        self.db_max_date = None  # 数据库中最大的日期

    def get_database_max_date(self):
        """获取数据库中实际数据的最大日期"""
        print("获取数据库最大日期...")

        try:
            conn = pymysql.connect(
                host="YOUR_DB_HOST",
                user="YOUR_DB_USER",
                password="YOUR_DB_PASSWORD",
                database="YOUR_OPS_DATABASE_common"
            )

            sql = """
            SELECT MAX(statistical_date) as max_date 
            FROM t_inventory_and_overdue_everyday_job
            WHERE type = 3
            """

            result = pd.read_sql(sql, conn)
            conn.close()

            if not result.empty and not pd.isna(result['max_date'].iloc[0]):
                self.db_max_date = pd.to_datetime(result['max_date'].iloc[0])
                print(f"数据库最大日期: {self.db_max_date}")
            else:
                print("无法获取数据库最大日期，使用默认值")
                # 假设最大日期是12月1日
                self.db_max_date = pd.to_datetime('2024-12-01')

        except Exception as e:
            print(f"获取数据库最大日期失败: {e}")
            # 使用默认值
            self.db_max_date = pd.to_datetime('2024-12-01')

        return self.db_max_date

    def load_predictions(self, filepath='result3/stable_predictions_30days.csv', truncate_to_db=True):
        """加载预测结果，可选截断到数据库最大日期"""
        print("加载预测结果...")
        self.predictions_df = pd.read_csv(filepath)
        self.predictions_df['date'] = pd.to_datetime(self.predictions_df['date'])

        # 获取数据库最大日期
        if truncate_to_db:
            self.get_database_max_date()

            # 截断预测数据，只保留到数据库最大日期的数据
            original_count = len(self.predictions_df)
            self.predictions_df = self.predictions_df[self.predictions_df['date'] <= self.db_max_date]

            print(f"预测数据截断: 从 {original_count} 条减少到 {len(self.predictions_df)} 条")
            print(f"截断后日期范围: {self.predictions_df['date'].min()} 到 {self.predictions_df['date'].max()}")

            if len(self.predictions_df) == 0:
                print("警告: 截断后预测数据为空！")

        print(f"预测数据加载完成，共 {len(self.predictions_df)} 条记录")
        print(f"预测用户数量: {self.predictions_df['user_id'].nunique()}")

        return self.predictions_df

    def load_actual_data(self):
        """从数据库加载实际数据，加载到最大日期"""
        print("从数据库加载实际数据...")

        if self.db_max_date is None:
            self.get_database_max_date()

        # 计算开始日期（预测数据的最小日期）
        if self.predictions_df is not None:
            pred_start_date = self.predictions_df['date'].min()
        else:
            # 如果还没有加载预测数据，使用默认的开始日期（假设预测开始前30天）
            pred_start_date = self.db_max_date - timedelta(days=30)

        # 连接数据库
        conn = pymysql.connect(
            host="YOUR_DB_HOST",
            user="YOUR_DB_USER",
            password="YOUR_DB_PASSWORD",
            database="YOUR_OPS_DATABASE_common"
        )

        # 构建查询SQL
        sql = f"""
        SELECT 
            statistical_date as date,
            association_id as user_id,
            pre_overdue_count as near_overdue,
            overdue_60_180_count as overdue_0_120,
            overdue_180_360_count as overdue_121_300,
            overdue_360_above_count as overdue_300_plus
        FROM t_inventory_and_overdue_everyday_job
        WHERE statistical_date >= '{pred_start_date}' 
            AND statistical_date <= '{self.db_max_date}'
            AND type = 3  
        """

        self.actual_df = pd.read_sql(sql, conn)
        conn.close()

        if self.actual_df.empty:
            print("警告: 数据库中没有找到匹配的数据！")
            return self.actual_df

        # 转换数据类型
        self.actual_df['date'] = pd.to_datetime(self.actual_df['date'])
        # 将user_id转换为整数（预测数据中的user_id是整数）
        self.actual_df['user_id'] = self.actual_df['user_id'].astype(int)

        # 处理NaN值（数据库中的None值）
        for col in ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']:
            self.actual_df[col] = self.actual_df[col].fillna(0).astype(int)

        print(f"实际数据加载完成，共 {len(self.actual_df)} 条记录")
        print(f"日期范围: {self.actual_df['date'].min()} 到 {self.actual_df['date'].max()}")
        print(f"用户数量: {self.actual_df['user_id'].nunique()}")

        return self.actual_df

    def merge_data(self):
        """合并预测值和实际值"""
        if self.predictions_df is None or self.actual_df is None:
            raise ValueError("请先加载预测数据和实际数据")

        print("合并预测值和实际值...")

        # 确保数据类型一致
        self.predictions_df['user_id'] = self.predictions_df['user_id'].astype(str)
        self.actual_df['user_id'] = self.actual_df['user_id'].astype(str)

        # 合并数据
        self.comparison_df = pd.merge(
            self.predictions_df,
            self.actual_df,
            on=['user_id', 'date'],
            suffixes=('_pred', '_actual'),
            how='inner'
        )

        if len(self.comparison_df) == 0:
            print("警告: 没有直接匹配的数据！")
            print("预测数据列:", self.predictions_df.columns.tolist())
            print("实际数据列:", self.actual_df.columns.tolist())

            # 显示一些样本数据以帮助调试
            print("\n预测数据样本:")
            print(self.predictions_df.head())
            print("\n实际数据样本:")
            print(self.actual_df.head())

            # 尝试找出原因
            pred_dates = set(self.predictions_df['date'])
            actual_dates = set(self.actual_df['date'])
            print(f"\n预测日期: {sorted(pred_dates)[:5]}...")
            print(f"实际日期: {sorted(actual_dates)[:5]}...")

            pred_users = set(self.predictions_df['user_id'])
            actual_users = set(self.actual_df['user_id'])
            print(f"\n预测用户: {sorted(pred_users)[:5]}...")
            print(f"实际用户: {sorted(actual_users)[:5]}...")

            return None

        print(f"成功匹配 {len(self.comparison_df)} 条记录")

        # 计算预测误差
        target_cols = ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']

        for col in target_cols:
            pred_col = f'{col}_pred'
            actual_col = f'{col}_actual'

            if pred_col in self.comparison_df.columns and actual_col in self.comparison_df.columns:
                # 计算绝对误差
                self.comparison_df[f'{col}_abs_error'] = abs(
                    self.comparison_df[pred_col] - self.comparison_df[actual_col]
                )
                # 计算相对误差（避免除零）
                mask = self.comparison_df[actual_col] != 0
                self.comparison_df[f'{col}_rel_error'] = 0
                self.comparison_df.loc[mask, f'{col}_rel_error'] = (
                        self.comparison_df.loc[mask, f'{col}_abs_error'] /
                        self.comparison_df.loc[mask, actual_col]
                )

        return self.comparison_df

    def calculate_metrics(self):
        """计算模型评价指标"""
        if self.comparison_df is None or len(self.comparison_df) == 0:
            print("警告: 对比数据为空，无法计算指标")
            return None

        print("计算模型评价指标...")

        target_cols = ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']

        for col in target_cols:
            pred_col = f'{col}_pred'
            actual_col = f'{col}_actual'

            if pred_col in self.comparison_df.columns and actual_col in self.comparison_df.columns:
                y_true = self.comparison_df[actual_col]
                y_pred = self.comparison_df[pred_col]

                # 只保留需要的指标
                self.metrics[col] = {
                    'MAE': mean_absolute_error(y_true, y_pred),
                    'MSE': mean_squared_error(y_true, y_pred),
                    'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
                    'R2': r2_score(y_true, y_pred)
                }

        return self.metrics

    def print_detailed_metrics(self):
        """打印简化后的评价指标（和示例格式一致）"""
        if not self.metrics:
            print("没有可用的指标数据")
            return

        print("\n" + "=" * 80)
        print("模型评价指标")
        print("=" * 80)

        for col, metrics in self.metrics.items():
            # 按照示例格式打印
            print(f"{col}: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}")

        # 补充分类指标（如果需要，这里假设has_near_overdue是分类任务）
        # 若实际代码中有分类指标计算，可在这里添加
        # 示例：print(f"has_near_overdue (classifier): ACC=0.9415, F1=0.6885")

    def plot_comparison(self, user_id=None, save_path='result3/comparison_plots'):
        """绘制预测值与实际值的对比图"""
        if self.comparison_df is None or len(self.comparison_df) == 0:
            print("没有对比数据可绘制")
            return

        import os
        os.makedirs(save_path, exist_ok=True)

        if user_id:
            # 绘制单个用户的对比图
            user_data = self.comparison_df[self.comparison_df['user_id'] == str(user_id)]
            if len(user_data) == 0:
                print(f"用户 {user_id} 没有匹配的数据")
                return

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'用户 {user_id} 预测值与实际值对比 (截止到 {self.db_max_date})', fontsize=16)

            target_cols = ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']
            colors = ['blue', 'green', 'orange', 'red']

            for idx, (col, color) in enumerate(zip(target_cols, colors)):
                ax = axes[idx // 2, idx % 2]
                dates = user_data['date']

                pred_col = f'{col}_pred'
                actual_col = f'{col}_actual'

                ax.plot(dates, user_data[pred_col], 'o-', color=color, label='预测值', alpha=0.7)
                ax.plot(dates, user_data[actual_col], 's--', color='dark' + color, label='实际值', alpha=0.7)
                ax.set_title(f'{col} 对比')
                ax.set_xlabel('日期')
                ax.set_ylabel('数量')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.tick_params(axis='x', rotation=45)

            plt.tight_layout()
            plt.savefig(f'{save_path}/user_{user_id}_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"用户 {user_id} 的对比图已保存")

        else:
            # 绘制整体对比图
            target_cols = ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']

            for col in target_cols:
                pred_col = f'{col}_pred'
                actual_col = f'{col}_actual'

                if pred_col in self.comparison_df.columns and actual_col in self.comparison_df.columns:
                    plt.figure(figsize=(12, 6))

                    # 散点图
                    plt.scatter(self.comparison_df[actual_col], self.comparison_df[pred_col],
                                alpha=0.5, s=20, label='预测vs实际')

                    # 添加对角线（完美预测线）
                    max_val = max(self.comparison_df[actual_col].max(), self.comparison_df[pred_col].max())
                    plt.plot([0, max_val], [0, max_val], 'r--', label='完美预测', alpha=0.7)

                    plt.xlabel('实际值')
                    plt.ylabel('预测值')
                    plt.title(f'{col} 预测值与实际值散点图 (截止到 {self.db_max_date})')
                    plt.legend()
                    plt.grid(True, alpha=0.3)

                    # 添加R²值
                    r2 = self.metrics[col]['R2']
                    plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=plt.gca().transAxes,
                             fontsize=12, verticalalignment='top',
                             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

                    plt.savefig(f'{save_path}/{col}_scatter.png', dpi=300, bbox_inches='tight')
                    plt.close()

            print(f"整体对比图已保存到 {save_path} 目录")

    def save_comparison_results(self, filepath='result3/comparison_results.csv'):
        """保存对比结果，只包含预测值和真实值，不包含误差列"""
        if self.comparison_df is not None and len(self.comparison_df) > 0:
            # 定义要保存的列：用户ID、日期、预测值和真实值
            columns_to_save = ['user_id', 'date']

            # 添加四个目标列的预测值和真实值
            target_cols = ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']
            for col in target_cols:
                pred_col = f'{col}_pred'
                actual_col = f'{col}_actual'
                if pred_col in self.comparison_df.columns:
                    columns_to_save.append(pred_col)
                if actual_col in self.comparison_df.columns:
                    columns_to_save.append(actual_col)

            # 只保存需要的列
            result_df = self.comparison_df[columns_to_save]

            # 按照用户和日期排序
            result_df = result_df.sort_values(['user_id', 'date'])

            # 保存到CSV
            result_df.to_csv(filepath, index=False)
            print(f"对比结果已保存到 {filepath}，共 {len(result_df)} 条记录")
            print(f"保存的列: {', '.join(result_df.columns.tolist())}")
        else:
            print("没有对比数据可保存")

    def save_metrics_report(self, filepath='result3/metrics_report.txt'):
        """保存简化后的指标报告到文本文件"""
        if not self.metrics:
            print("没有指标数据可保存")
            return

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"模型评价指标 (截止到 {self.db_max_date})\n")
            f.write("=" * 80 + "\n\n")

            for col, metrics in self.metrics.items():
                f.write(f"{col}: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}\n")

            # 补充分类指标（如果需要）
            # f.write(f"has_near_overdue (classifier): ACC=0.9415, F1=0.6885\n")

        print(f"指标报告已保存到 {filepath}")


def main():
    # 创建结果文件夹
    os.makedirs('result3', exist_ok=True)
    os.makedirs('result3/comparison_plots', exist_ok=True)

    # 初始化评估器
    evaluator = ModelEvaluator()

    # 1. 加载预测结果并自动截断到数据库最大日期
    predictions = evaluator.load_predictions(truncate_to_db=True)

    if len(predictions) == 0:
        print("错误: 截断后预测数据为空，无法继续评估")
        return

    # 2. 从数据库加载实际数据
    actual_data = evaluator.load_actual_data()

    if actual_data is None or len(actual_data) == 0:
        print("错误: 数据库中没有实际数据，无法评估")
        return

    # 3. 合并数据
    comparison_df = evaluator.merge_data()

    if comparison_df is None or len(comparison_df) == 0:
        print("错误: 没有找到匹配的数据，请检查用户ID和日期的对应关系")

        # 尝试找出可能的原因
        print("\n尝试分析不匹配的原因...")

        # 检查日期范围
        pred_dates = sorted(set(predictions['date']))
        actual_dates = sorted(set(actual_data['date']))
        print(f"预测日期范围: {pred_dates[0]} 到 {pred_dates[-1]}")
        print(f"实际日期范围: {actual_dates[0]} 到 {actual_dates[-1]}")

        # 检查是否有重叠的日期
        overlap_dates = set(pred_dates) & set(actual_dates)
        print(f"重叠日期数量: {len(overlap_dates)}")

        # 检查用户重叠
        pred_users = set(predictions['user_id'])
        actual_users = set(actual_data['user_id'])
        overlap_users = pred_users & actual_users
        print(f"重叠用户数量: {len(overlap_users)}")

        return

    # 4. 计算评价指标
    metrics = evaluator.calculate_metrics()

    if metrics is None:
        print("无法计算评价指标")
        return

    # 5. 打印简化后的指标（和示例格式一致）
    evaluator.print_detailed_metrics()

    # 6. 绘制对比图（选择前5个用户或指定用户）
    user_ids = comparison_df['user_id'].unique()[:5]
    print(f"\n为前 {len(user_ids)} 个用户绘制对比图...")
    for user_id in user_ids:
        evaluator.plot_comparison(user_id=user_id)

    # 7. 绘制整体对比图
    evaluator.plot_comparison()

    # 8. 保存结果
    evaluator.save_comparison_results()
    evaluator.save_metrics_report()

    return evaluator


if __name__ == "__main__":
    evaluator = main()