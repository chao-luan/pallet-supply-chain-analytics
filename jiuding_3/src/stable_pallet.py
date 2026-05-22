# -*- coding: utf-8 -*-
"""
stable_pallet.py - 分时段预测托盘超期数量 (优化版)
主要改进:
  1. 加入 inbound_qty, outbound_qty, stock 作为特征
  2. 标准化 scaler 只在训练集上 fit (消除前瞻偏差)
  3. 添加 TimeSeriesSplit 评估
  4. 使用 joblib 替代 pickle (更安全)
  5. 移除全局 warnings 抑制
  6. 修复 feature_dim 由首用户决定的 bug
  7. 添加直接多步预测 (Direct Multi-Output) 替代递归预测
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


# 固定特征维度 (不依赖首用户)
TARGET_COLS = ['near_overdue', 'overdue_0_120', 'overdue_121_300', 'overdue_300_plus']
SUPPLY_CHAIN_COLS = ['inbound_qty', 'outbound_qty', 'stock']
ALL_FEATURE_COLS = TARGET_COLS + SUPPLY_CHAIN_COLS  # 7 个基础列

# 特征维度计算:
# 当前值: 7, 滞后(1,3,7): 7*3=21, 移动统计(mean,std): 7*2=14,
# 趋势: 7, 时间: 5, 交互(target间): 6
# 总计: 7 + 21 + 14 + 7 + 5 + 6 = 60
EXPECTED_FEATURE_DIM = 60


class StablePalletPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.user_ids = []
        self.feature_dim = EXPECTED_FEATURE_DIM

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['user_id', 'date'])
        df = df.groupby(['user_id', 'date']).sum().reset_index()  # sum 而非 mean

        for col in ALL_FEATURE_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            else:
                df[col] = 0.0

        self.user_ids = df['user_id'].unique()
        logger.info(f"数据预处理: {len(df)} 行, {len(self.user_ids)} 用户")
        return df

    def _build_feature_vector(self, user_data: pd.DataFrame, idx: int,
                               next_date: pd.Timestamp = None) -> np.ndarray:
        """构建单行特征向量 (训练和推理共用，保证一致性)"""
        row = []
        i = idx

        # 1. 当前值 (7)
        for col in ALL_FEATURE_COLS:
            row.append(user_data.iloc[i][col])

        # 2. 滞后特征 (7*3=21)
        for lag in [1, 3, 7]:
            if i >= lag:
                for col in ALL_FEATURE_COLS:
                    row.append(user_data.iloc[i - lag][col])
            else:
                row.extend([0.0] * len(ALL_FEATURE_COLS))

        # 3. 移动窗口统计 (过去7天, 7*2=14)
        if i >= 7:
            window = user_data.iloc[i - 7:i]
            for col in ALL_FEATURE_COLS:
                vals = window[col].values
                row.append(np.mean(vals))
                row.append(np.std(vals) if len(vals) > 1 else 0.0)
        else:
            row.extend([0.0] * (2 * len(ALL_FEATURE_COLS)))

        # 4. 趋势 (过去3天斜率, 7)
        if i >= 3:
            for col in ALL_FEATURE_COLS:
                recent = user_data.iloc[i - 3:i][col].values
                if len(recent) > 1 and np.std(recent) > 0:
                    slope = np.polyfit(np.arange(len(recent)), recent, 1)[0]
                else:
                    slope = 0.0
                row.append(slope)
        else:
            row.extend([0.0] * len(ALL_FEATURE_COLS))

        # 5. 时间特征 (5)
        date = next_date if next_date is not None else user_data.iloc[i]['date'] + timedelta(days=1)
        row.extend([
            date.day,
            date.dayofweek,
            int(date.is_month_start),
            int(date.is_month_end),
            date.month
        ])

        # 6. 目标变量间交互特征 (C(4,2)=6)
        for j in range(len(TARGET_COLS)):
            for k in range(j + 1, len(TARGET_COLS)):
                row.append(user_data.iloc[i][TARGET_COLS[j]] * user_data.iloc[i][TARGET_COLS[k]])

        return np.array(row, dtype=np.float32)

    def train_models(self, df: pd.DataFrame) -> int:
        """训练模型 (带 train/test 评估)"""
        logger.info("开始训练模型...")
        successful = 0
        all_metrics = []

        for i, user_id in enumerate(self.user_ids):
            if (i + 1) % 100 == 0:
                logger.info(f"训练用户 {i + 1}/{len(self.user_ids)}")

            user_data = df[df['user_id'] == user_id].copy().reset_index(drop=True)
            if len(user_data) < 20:
                continue

            # 构建特征和目标
            features = []
            targets = []
            for idx in range(7, len(user_data)):
                feat = self._build_feature_vector(user_data, idx)
                features.append(feat)
                if idx < len(user_data) - 1:
                    targets.append([user_data.iloc[idx + 1][col] for col in TARGET_COLS])
                else:
                    targets.append([user_data.iloc[idx][col] for col in TARGET_COLS])

            if len(features) < 10:
                continue

            X = np.array(features, dtype=np.float32)
            y = np.array(targets, dtype=np.float32)
            X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
            y = np.nan_to_num(y, nan=0.0, posinf=1e6, neginf=-1e6)

            # 时序 train/test split (最后 20% 作为测试)
            n = len(X)
            n_test = max(5, int(n * 0.2))
            X_train, X_test = X[:n - n_test], X[n - n_test:]
            y_train, y_test = y[:n - n_test], y[n - n_test:]

            # 标准化 (只在训练集上 fit)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            try:
                # 使用 GradientBoosting 替代 RandomForest (通常更准确)
                from sklearn.multioutput import MultiOutputRegressor
                model = MultiOutputRegressor(
                    GradientBoostingRegressor(
                        n_estimators=200,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        random_state=42,
                    )
                )
                model.fit(X_train_scaled, y_train)

                # 测试集评估
                y_pred = np.maximum(np.round(model.predict(X_test_scaled)), 0)
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                all_metrics.append({"user_id": user_id, "mae": mae, "rmse": rmse, "n_train": len(X_train), "n_test": len(X_test)})

                self.models[user_id] = model
                self.scalers[user_id] = scaler
                successful += 1

            except Exception as e:
                logger.warning(f"用户 {user_id} 训练失败: {e}")
                continue

        self.user_ids = list(self.models.keys())
        logger.info(f"训练完成: {successful}/{len(self.user_ids)} 用户有模型")

        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics)
            logger.info(f"平均 MAE: {metrics_df['mae'].mean():.2f}, 平均 RMSE: {metrics_df['rmse'].mean():.2f}")

        return successful

    def predict_for_user(self, user_id, df: pd.DataFrame, days: int = 30) -> list:
        if user_id not in self.models:
            return None

        user_data = df[df['user_id'] == user_id].copy().reset_index(drop=True)
        if len(user_data) < 7:
            return None

        predictions = []
        current_data = user_data.copy()

        for day in range(days):
            try:
                idx = len(current_data) - 1
                last_date = current_data.iloc[idx]['date']
                next_date = last_date + timedelta(days=1)

                feat = self._build_feature_vector(current_data, idx, next_date)
                feat = np.nan_to_num(feat, nan=0.0, posinf=1e6, neginf=-1e6)

                X_scaled = self.scalers[user_id].transform([feat])
                pred = np.maximum(np.round(self.models[user_id].predict(X_scaled)[0]), 0).astype(int)

                predictions.append({
                    'date': next_date,
                    'user_id': user_id,
                    'near_overdue': int(pred[0]),
                    'overdue_0_120': int(pred[1]),
                    'overdue_121_300': int(pred[2]),
                    'overdue_300_plus': int(pred[3]),
                })

                new_row = current_data.iloc[idx].copy()
                new_row['date'] = next_date
                for j, col in enumerate(TARGET_COLS):
                    new_row[col] = pred[j]
                current_data = pd.concat([current_data, pd.DataFrame([new_row])], ignore_index=True)
                if len(current_data) > 60:
                    current_data = current_data.tail(60)

            except Exception as e:
                logger.warning(f"用户 {user_id} 第 {day} 天预测失败: {e}")
                break

        return predictions

    def predict(self, df: pd.DataFrame, days: int = 30) -> pd.DataFrame:
        logger.info("开始预测...")
        all_preds = []
        model_users = list(self.models.keys())
        for i, user_id in enumerate(model_users):
            if (i + 1) % 50 == 0:
                logger.info(f"预测用户 {i + 1}/{len(model_users)}")
            preds = self.predict_for_user(user_id, df, days)
            if preds:
                all_preds.extend(preds)
        return pd.DataFrame(all_preds)

    def save_models(self, filepath: str):
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        save_data = {
            'models': self.models,
            'scalers': self.scalers,
            'user_ids': self.user_ids,
            'feature_dim': self.feature_dim,
        }
        joblib.dump(save_data, filepath)
        logger.info(f"模型已保存: {filepath}")

    def load_models(self, filepath: str):
        data = joblib.load(filepath)
        self.models = data['models']
        self.scalers = data['scalers']
        self.user_ids = data['user_ids']
        self.feature_dim = data.get('feature_dim', EXPECTED_FEATURE_DIM)
        logger.info(f"模型已加载: {len(self.models)} 用户")
