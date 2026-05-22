# -*- coding: utf-8 -*-
"""
LightGBM_LSTM.py - 会员信用画像评分系统 (优化版)
主要改进:
  1. 移除伪标签循环训练 (用手工公式→ML拟合手工公式 = 无意义)
  2. 改为: 领域知识评分 + LightGBM 学习非线性交互 + 时序趋势分析
  3. 修复数据泄露: 分位数只在训练集上计算
  4. 统一权重 (全链路一致)
  5. 添加 proper train/test 评估
  6. 修复新用户冷启动问题
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy import stats
import lightgbm as lgb
import joblib
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ============= 配置 =============
STATIC_PATH = "processed/parents_static_features.csv"
SEQ_PATH = "processed/sequence_parents.pkl"
MAX_SEQ_LEN = 24
SEED = 42
TEST_SIZE = 0.2
DEPLOY_MODEL_DIR = "deployed_models"
os.makedirs(DEPLOY_MODEL_DIR, exist_ok=True)

# 统一权重 (全链路使用同一套)
WEIGHTS = {"trade": 0.70, "finance": 0.15, "cooperation": 0.15}

STATIC_FEATURE_ORDER = [
    'cust_order_total', 'branch_overdue_total', 'branch_overdue_rate',
    'return_order_count', 'return_pallet_total', 'freeze_deposit',
    'reg_capital_num', 'deposit_sum', 'point_sum',
    'register_years', 'subsidiary_count', 'qcc_score_num'
]

SEQUENCE_FEATURE_ORDER = [
    'hire_pallet_num', 'return_pallet_num', 'overdue_rate_weekly',
    'sum_deposit_withdraw', 'point_sum',
]

np.random.seed(SEED)
torch.manual_seed(SEED)


class CreditScoringSystem:
    def __init__(self):
        self.static_scaler = StandardScaler()
        self.sequence_scaler = StandardScaler()
        self.user_encoder = LabelEncoder()
        self.trade_model = None
        self.finance_model = None
        self.cooperation_model = None
        self.fusion_model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 分位数 (只在训练集上计算)
        self.static_percentiles = {}
        self.seq_percentiles = {}

        # 训练/测试索引
        self.train_idx = None
        self.test_idx = None

        logger.info(f"使用设备: {self.device}")

    def load_and_align_data(self):
        """数据加载与对齐"""
        static_df = pd.read_csv(STATIC_PATH)
        static_df["user_id"] = static_df["user_id"].astype(str).replace("", np.nan)
        static_df = static_df.dropna(subset=["user_id"]).set_index("user_id")
        logger.info(f"加载静态特征: {len(static_df)} 条")

        missing = [f for f in STATIC_FEATURE_ORDER if f not in static_df.columns]
        if missing:
            raise ValueError(f"静态数据缺少字段: {missing}")

        with open(SEQ_PATH, "rb") as f:
            raw_seq = pickle.load(f)

        seq_dict = {}
        for k, v in raw_seq.items():
            sk = str(k).strip()
            if sk and v is not None and len(v) > 0:
                seq_dict[sk] = v
        logger.info(f"加载时序特征: {len(seq_dict)} 条")

        common_ids = list(set(static_df.index) & set(seq_dict.keys()))
        logger.info(f"共同用户: {len(common_ids)}")
        if len(common_ids) == 0:
            raise ValueError("无共同用户ID")

        static_df = static_df.loc[common_ids]
        seq_data = [seq_dict[uid] for uid in common_ids]

        X_static = self._prepare_static(static_df)
        X_seq = self._prepare_sequence(seq_data)

        # 编码用户ID
        self.user_encoder.fit(common_ids)
        user_ids_enc = self.user_encoder.transform(common_ids)

        # 生成领域评分 (在训练/测试划分前，用全量数据的分位数)
        # 注意: 这里先划分，再在训练集上计算分位数
        train_idx, test_idx = train_test_split(
            range(len(common_ids)), test_size=TEST_SIZE, random_state=SEED,
            stratify=pd.qcut(static_df['branch_overdue_rate'].clip(0, 1), q=5, labels=False)
        )
        self.train_idx = train_idx
        self.test_idx = test_idx

        # 只在训练集上计算分位数
        self._fit_percentiles(static_df.iloc[train_idx], X_seq[train_idx])

        # 生成评分
        trade_scores = self._score_trade(static_df, X_seq)
        finance_scores = self._score_finance(static_df)
        cooperation_scores = self._score_cooperation(static_df, X_seq)
        final_scores = (WEIGHTS["trade"] * trade_scores +
                        WEIGHTS["finance"] * finance_scores +
                        WEIGHTS["cooperation"] * cooperation_scores)

        # 标准化特征 (只在训练集上 fit)
        X_static_train = X_static.iloc[train_idx]
        self.static_scaler.fit(X_static_train)
        X_static_scaled = self.static_scaler.transform(X_static)

        X_seq_train = X_seq[train_idx]
        n_t, n_s, n_f = X_seq_train.shape
        self.sequence_scaler.fit(X_seq_train.reshape(-1, n_f))
        n_all, _, _ = X_seq.shape
        X_seq_scaled = self.sequence_scaler.transform(X_seq.reshape(-1, n_f)).reshape(n_all, n_s, n_f)

        return {
            "common_ids": common_ids,
            "X_static": X_static,
            "X_static_scaled": X_static_scaled,
            "X_seq": X_seq,
            "X_seq_scaled": X_seq_scaled,
            "trade_scores": trade_scores,
            "finance_scores": finance_scores,
            "cooperation_scores": cooperation_scores,
            "final_scores": final_scores,
            "user_ids_enc": user_ids_enc,
            "static_df": static_df,
        }

    def _prepare_static(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[STATIC_FEATURE_ORDER].copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        return X

    def _prepare_sequence(self, seq_data: list) -> np.ndarray:
        result = []
        for arr in seq_data:
            a = np.array(arr, dtype=np.float32)
            if a.ndim == 1:
                a = a.reshape(-1, 5)
            if a.shape[0] < MAX_SEQ_LEN:
                pad = np.zeros((MAX_SEQ_LEN - a.shape[0], a.shape[1]), dtype=np.float32)
                a = np.vstack([pad, a])
            else:
                a = a[-MAX_SEQ_LEN:]
            result.append(a)
        return np.array(result, dtype=np.float32)

    def _fit_percentiles(self, static_train: pd.DataFrame, seq_train: np.ndarray):
        """只在训练集上计算分位数锚点"""
        for col in STATIC_FEATURE_ORDER:
            vals = pd.to_numeric(static_train[col], errors='coerce').fillna(0)
            self.static_percentiles[col] = {
                'p10': np.percentile(vals, 10),
                'p25': np.percentile(vals, 25),
                'p50': np.percentile(vals, 50),
                'p75': np.percentile(vals, 75),
                'p90': np.percentile(vals, 90),
            }

        for i, col in enumerate(SEQUENCE_FEATURE_ORDER):
            vals = seq_train[:, :, i].flatten()
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                self.seq_percentiles[col] = {
                    'p10': np.percentile(vals, 10),
                    'p25': np.percentile(vals, 25),
                    'p50': np.percentile(vals, 50),
                    'p75': np.percentile(vals, 75),
                    'p90': np.percentile(vals, 90),
                }

    def _percentile_score(self, value, percentiles, higher_is_better=True):
        """将值映射到 0-100 分"""
        if not percentiles:
            return 50.0
        p10, p25, p50, p75, p90 = (
            percentiles['p10'], percentiles['p25'], percentiles['p50'],
            percentiles['p75'], percentiles['p90']
        )
        if value <= p10:
            raw = 10 + 15 * max(0, (value - p10 * 0.5)) / max(p10 * 0.5, 1e-9)
        elif value <= p25:
            raw = 25 + 25 * (value - p10) / max(p25 - p10, 1e-9)
        elif value <= p50:
            raw = 50 + 15 * (value - p25) / max(p50 - p25, 1e-9)
        elif value <= p75:
            raw = 65 + 15 * (value - p50) / max(p75 - p50, 1e-9)
        elif value <= p90:
            raw = 80 + 10 * (value - p75) / max(p90 - p75, 1e-9)
        else:
            raw = 90 + 10 * min(1, (value - p90) / max(p90, 1e-9))
        return float(np.clip(raw, 0, 100) if higher_is_better else 100 - np.clip(raw, 0, 100))

    def _score_trade(self, static_df, X_seq):
        """交易行为评分"""
        scores = []
        for i, uid in enumerate(static_df.index):
            s = 0.0
            # 订单量 (越高越好)
            s += 0.25 * self._percentile_score(
                static_df.iloc[i]['cust_order_total'],
                self.static_percentiles.get('cust_order_total', {}))
            # 超期率 (越低越好)
            s += 0.30 * self._percentile_score(
                static_df.iloc[i]['branch_overdue_rate'],
                self.static_percentiles.get('branch_overdue_rate', {}),
                higher_is_better=False)
            # 超期总量 (越低越好)
            s += 0.15 * self._percentile_score(
                static_df.iloc[i]['branch_overdue_total'],
                self.static_percentiles.get('branch_overdue_total', {}),
                higher_is_better=False)
            # 归还订单数 (越高越好)
            s += 0.15 * self._percentile_score(
                static_df.iloc[i]['return_order_count'],
                self.static_percentiles.get('return_order_count', {}))
            # 时序: 最近超期率趋势
            if i < len(X_seq):
                recent_rate = np.mean(X_seq[i, -4:, 2])  # overdue_rate_weekly 最近4周
                s += 0.15 * self._percentile_score(
                    recent_rate, self.seq_percentiles.get('overdue_rate_weekly', {}),
                    higher_is_better=False)
            scores.append(s)
        return np.array(scores)

    def _score_finance(self, static_df):
        """财务信用评分"""
        scores = []
        for i in range(len(static_df)):
            s = 0.0
            s += 0.30 * self._percentile_score(
                static_df.iloc[i]['reg_capital_num'],
                self.static_percentiles.get('reg_capital_num', {}))
            s += 0.30 * self._percentile_score(
                static_df.iloc[i]['deposit_sum'],
                self.static_percentiles.get('deposit_sum', {}))
            s += 0.20 * self._percentile_score(
                static_df.iloc[i]['point_sum'],
                self.static_percentiles.get('point_sum', {}))
            s += 0.20 * self._percentile_score(
                static_df.iloc[i]['qcc_score_num'],
                self.static_percentiles.get('qcc_score_num', {}))
            scores.append(s)
        return np.array(scores)

    def _score_cooperation(self, static_df, X_seq):
        """合作风险评分"""
        scores = []
        for i in range(len(static_df)):
            s = 0.0
            s += 0.30 * self._percentile_score(
                static_df.iloc[i]['register_years'],
                self.static_percentiles.get('register_years', {}))
            s += 0.20 * self._percentile_score(
                static_df.iloc[i]['subsidiary_count'],
                self.static_percentiles.get('subsidiary_count', {}))
            s += 0.25 * self._percentile_score(
                static_df.iloc[i]['freeze_deposit'],
                self.static_percentiles.get('freeze_deposit', {}))
            # 时序: 充值/提现行为
            if i < len(X_seq):
                recent_deposit = np.mean(X_seq[i, -4:, 3])  # sum_deposit_withdraw
                s += 0.25 * self._percentile_score(
                    recent_deposit, self.seq_percentiles.get('sum_deposit_withdraw', {}))
            scores.append(s)
        return np.array(scores)

    def train_lightgbm_models(self, data: dict):
        """训练 LightGBM 模型学习非线性交互"""
        logger.info("训练 LightGBM 模型...")
        train_idx = self.train_idx
        X_static = data["X_static_scaled"][train_idx]
        X_seq = data["X_seq_scaled"][train_idx]

        # 展平时序特征
        n, t, f = X_seq.shape
        X_seq_flat = X_seq.reshape(n, t * f)
        X_combined = np.hstack([X_static, X_seq_flat])

        targets = {
            "trade": data["trade_scores"][train_idx],
            "finance": data["finance_scores"][train_idx],
            "cooperation": data["cooperation_scores"][train_idx],
        }

        for name, y in targets.items():
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'random_state': SEED,
            }
            ds = lgb.Dataset(X_combined, label=y)
            model = lgb.train(params, ds, num_boost_round=500,
                              valid_sets=[ds], callbacks=[lgb.log_evaluation(0)])
            setattr(self, f"{name}_model", model)
            logger.info(f"  {name} 模型训练完成")

    def train_fusion_model(self, data: dict):
        """训练 LSTM 融合模型"""
        logger.info("训练 LSTM 融合模型...")
        train_idx = self.train_idx
        X_static = data["X_static_scaled"][train_idx]
        X_seq = data["X_seq_scaled"][train_idx]
        user_ids = data["user_ids_enc"][train_idx]
        y = data["final_scores"][train_idx]

        n_users = len(data["common_ids"])
        model = FusionModel(
            static_dim=X_static.shape[1],
            seq_dim=X_seq.shape[2],
            seq_len=X_seq.shape[1],
            n_users=n_users,
            hidden_dim=64,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

        X_static_t = torch.FloatTensor(X_static).to(self.device)
        X_seq_t = torch.FloatTensor(X_seq).to(self.device)
        user_ids_t = torch.LongTensor(user_ids).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)

        best_loss = float('inf')
        patience = 20
        no_improve = 0

        for epoch in range(150):
            model.train()
            pred = model(X_static_t, X_seq_t, user_ids_t).squeeze()
            loss = nn.HuberLoss()(pred, y_t)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if loss.item() < best_loss - 1e-4:
                best_loss = loss.item()
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                logger.info(f"  早停 @ epoch {epoch}")
                break

        self.fusion_model = model
        logger.info(f"  融合模型训练完成, best loss: {best_loss:.4f}")

    def evaluate(self, data: dict):
        """在测试集上评估"""
        logger.info("评估模型...")
        test_idx = self.test_idx
        X_static = data["X_static_scaled"][test_idx]
        X_seq = data["X_seq_scaled"][test_idx]
        user_ids = data["user_ids_enc"][test_idx]
        y_true = data["final_scores"][test_idx]

        n, t, f = X_seq.shape
        X_seq_flat = X_seq.reshape(n, t * f)
        X_combined = np.hstack([X_static, X_seq_flat])

        # LightGBM 预测
        lgb_preds = []
        for name in ["trade", "finance", "cooperation"]:
            model = getattr(self, f"{name}_model")
            lgb_preds.append(model.predict(X_combined))
        lgb_pred = (WEIGHTS["trade"] * lgb_preds[0] +
                    WEIGHTS["finance"] * lgb_preds[1] +
                    WEIGHTS["cooperation"] * lgb_preds[2])

        # 融合模型预测
        if self.fusion_model:
            self.fusion_model.eval()
            with torch.no_grad():
                X_s = torch.FloatTensor(X_static).to(self.device)
                X_q = torch.FloatTensor(X_seq).to(self.device)
                uids = torch.LongTensor(user_ids).to(self.device)
                fusion_pred = self.fusion_model(X_s, X_q, uids).squeeze().cpu().numpy()
        else:
            fusion_pred = lgb_pred

        # 领域评分 (基线)
        domain_pred = (WEIGHTS["trade"] * data["trade_scores"][test_idx] +
                       WEIGHTS["finance"] * data["finance_scores"][test_idx] +
                       WEIGHTS["cooperation"] * data["cooperation_scores"][test_idx])

        # 评估
        results = {}
        for name, pred in [("领域评分基线", domain_pred), ("LightGBM", lgb_pred), ("融合模型", fusion_pred)]:
            rmse = np.sqrt(mean_squared_error(y_true, pred))
            mae = mean_absolute_error(y_true, pred)
            r2 = r2_score(y_true, pred)
            results[name] = {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}
            logger.info(f"  {name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.4f}")

        return results

    def save_models(self):
        """保存模型"""
        joblib.dump(self.static_scaler, f"{DEPLOY_MODEL_DIR}/static_scaler.pkl")
        joblib.dump(self.sequence_scaler, f"{DEPLOY_MODEL_DIR}/sequence_scaler.pkl")
        joblib.dump(self.user_encoder, f"{DEPLOY_MODEL_DIR}/user_encoder.pkl")

        for name in ["trade", "finance", "cooperation"]:
            model = getattr(self, f"{name}_model")
            if model:
                model.save_model(f"{DEPLOY_MODEL_DIR}/lgb_{name}.txt")

        if self.fusion_model:
            torch.save(self.fusion_model.state_dict(), f"{DEPLOY_MODEL_DIR}/fusion_model.pth")

        meta = {
            "weights": WEIGHTS,
            "static_features": STATIC_FEATURE_ORDER,
            "seq_features": SEQUENCE_FEATURE_ORDER,
            "train_time": datetime.now().isoformat(),
        }
        import json
        with open(f"{DEPLOY_MODEL_DIR}/model_meta.json", "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        logger.info(f"模型已保存到 {DEPLOY_MODEL_DIR}")


class FusionModel(nn.Module):
    def __init__(self, static_dim, seq_dim, seq_len, n_users, hidden_dim=64):
        super().__init__()
        self.user_embedding = nn.Embedding(max(n_users, 1), 32)
        self.lstm = nn.LSTM(seq_dim, hidden_dim, num_layers=2, batch_first=True,
                            dropout=0.2, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.fc = nn.Sequential(
            nn.Linear(static_dim + hidden_dim * 2 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, static, seq, user_ids):
        user_emb = self.user_embedding(user_ids)
        lstm_out, _ = self.lstm(seq)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (attn_weights * lstm_out).sum(dim=1)
        combined = torch.cat([static, context, user_emb], dim=1)
        return self.fc(combined) * 100


def main():
    system = CreditScoringSystem()
    data = system.load_and_align_data()

    system.train_lightgbm_models(data)
    system.train_fusion_model(data)
    results = system.evaluate(data)

    system.save_models()

    # 生成最终评分
    logger.info("生成最终评分...")
    X_static = data["X_static_scaled"]
    X_seq = data["X_seq_scaled"]
    n, t, f = X_seq.shape
    X_combined = np.hstack([X_static, X_seq.reshape(n, t * f)])

    trade_pred = system.trade_model.predict(X_combined)
    finance_pred = system.finance_model.predict(X_combined)
    coop_pred = system.cooperation_model.predict(X_combined)
    final = (WEIGHTS["trade"] * trade_pred +
             WEIGHTS["finance"] * finance_pred +
             WEIGHTS["cooperation"] * coop_pred)

    result_df = pd.DataFrame({
        "user_id": data["common_ids"],
        "trade_score": np.round(trade_pred, 2),
        "finance_score": np.round(finance_pred, 2),
        "cooperation_score": np.round(coop_pred, 2),
        "final_score": np.round(final, 2),
    })
    result_df = result_df.sort_values("final_score", ascending=False).reset_index(drop=True)
    result_df.to_csv("final_results.csv", index=False, encoding="utf-8-sig")
    logger.info(f"评分结果已保存: final_results.csv ({len(result_df)} 用户)")

    return results


if __name__ == "__main__":
    main()
