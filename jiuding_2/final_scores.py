import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import lightgbm as lgb
import warnings
import requests
from datetime import datetime

warnings.filterwarnings('ignore')


def push_results_to_api(results, api_url=None, timeout=30):
    """
    将预测结果推送到 FastAPI
    - api_url: 不传则从环境变量 SCORE_PUSH_URL 读取；再不传则用默认 http://localhost:8000/push_scores
    - 可选：环境变量 SCORE_PUSH_TOKEN（如果你将来想加鉴权）
    """
    # 1) 解析推送地址（优先级：函数参数 > 环境变量 > 默认值）
    env_url = os.getenv("SCORE_PUSH_URL", "").strip()
    api_url = (api_url or env_url or "http://localhost:8000/push_scores").strip()

    # 2) 可选 token（你当前 api.py 没校验 token；这里先预留，未来加鉴权不用再改 final_scores）
    token = os.getenv("SCORE_PUSH_TOKEN", "").strip()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    scores = []

    for _, row in results.iterrows():
        user_name = str(row.get("user_name", ""))
        poy_rank = row.get("POY_rank")
        fdy_rank = row.get("FDY_rank")
        poy_total = row.get("POY_total", 0)
        fdy_total = row.get("FDY_total", 0)

        # 检查不参与排名的原因
        if pd.isna(row.get("product_type")) or str(row.get("product_type", "")).strip() == "":
            rank_info = "缺少会员使用托盘类型的信息"
        elif row.get("is_inventory_all_zero") == 1:
            rank_info = "六个月内库存全为0，未参与排名"
        else:
            rank_parts = []
            if pd.notna(poy_rank):
                rank_parts.append(f"POY排名：{int(poy_rank)}/{int(poy_total)}")
            if pd.notna(fdy_rank):
                rank_parts.append(f"FDY排名：{int(fdy_rank)}/{int(fdy_total)}")
            rank_info = "，".join(rank_parts)

        scores.append({
            "user_id": str(row.get("user_id", "")),
            "user_name": user_name,
            "trade_score": float(row.get("trade_score", 0)),
            "finance_score": float(row.get("finance_score", 0)),
            "cooperation_score": float(row.get("cooperation_score", 0)),
            "final_score": float(row.get("final_score", 0)),
            "poy_rank": None if pd.isna(poy_rank) else int(poy_rank),
            "fdy_rank": None if pd.isna(fdy_rank) else int(fdy_rank),
            "rank_info": rank_info,
            "风险等级": str(row.get("风险等级", "")),
        })

    payload = {
        "scores": scores,
        "train_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    try:
        resp = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        print(f"✓ 成功推送 {len(scores)} 条评分到 API: {api_url}")
        return True
    except Exception as e:
        print(f"✗ 推送失败: {e} | api_url={api_url}")
        return False


class CreditScorePredictor:
    def __init__(self, model_dir="deployed_models"):
        self.model_dir = model_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载所有组件
        self._load_scalers()
        self._load_lgb_models()
        self._load_metadata()
        self._load_fusion_model()

        print(f"模型加载完成，使用设备: {self.device}")

    def _load_scalers(self):
        """加载标准化器"""
        self.static_scaler = joblib.load(os.path.join(self.model_dir, "static_scaler.pkl"))
        self.sequence_scaler = joblib.load(os.path.join(self.model_dir, "sequence_scaler.pkl"))
        self.user_encoder = joblib.load(os.path.join(self.model_dir, "user_encoder.pkl"))
        print("✓ 标准化器加载完成")

    def _load_lgb_models(self):
        """加载LightGBM模型"""
        lgb_dir = os.path.join(self.model_dir, "lgb_models")
        self.lgb_models = {}
        for dim in ['trade', 'finance', 'cooperation']:
            model_path = os.path.join(lgb_dir, f"lgb_model_{dim}.txt")
            self.lgb_models[dim] = lgb.Booster(model_file=model_path)
        print("✓ LightGBM模型加载完成")

    def _load_metadata(self):
        """加载模型元数据"""
        with open(os.path.join(self.model_dir, "model_metadata.pkl"), 'rb') as f:
            self.metadata = pickle.load(f)
        print("✓ 模型元数据加载完成")

    def _load_fusion_model(self):
        """加载融合模型"""

        # 重建模型架构
        class FusionModel(nn.Module):
            def __init__(self, num_users, static_dim, seq_dim, max_seq_len, hidden_dim):
                super().__init__()
                self.num_users = num_users
                self.max_seq_len = max_seq_len
                self.hidden_dim = hidden_dim

                # 用户嵌入层
                self.user_emb = nn.Embedding(num_users, embedding_dim=64)

                # 双向LSTM分支处理时序特征
                self.lstm = nn.LSTM(
                    input_size=seq_dim + 64,
                    hidden_size=hidden_dim,
                    num_layers=3,
                    batch_first=True,
                    dropout=0.3,
                    bidirectional=True
                )

                # 时序注意力机制
                self.temporal_attention = nn.MultiheadAttention(
                    embed_dim=hidden_dim * 2,
                    num_heads=8,
                    batch_first=True
                )

                self.lstm_fc = nn.Sequential(
                    nn.Linear(hidden_dim * 2, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64)
                )

                # LightGBM静态特征分支
                self.static_fc = nn.Sequential(
                    nn.Linear(static_dim, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64)
                )

                # 多头注意力融合层
                self.cross_attention = nn.MultiheadAttention(
                    embed_dim=64,
                    num_heads=8,
                    batch_first=True
                )

                # 改进的共享骨干网络
                self.backbone = nn.Sequential(
                    nn.Linear(64, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.4),
                    nn.Linear(256, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.Dropout(0.2)
                )

                # 三个维度输出头
                self.head_trade = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
                self.head_finance = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
                self.head_cooperation = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())

            def forward(self, user_ids, seq_data, static_feat):
                batch_size = user_ids.size(0)

                # 用户嵌入
                emb = self.user_emb(user_ids)
                emb_expand = emb.unsqueeze(1).repeat(1, self.max_seq_len, 1)

                # LSTM分支
                lstm_input = torch.cat([seq_data, emb_expand], dim=2)
                lstm_out, _ = self.lstm(lstm_input)

                # 时序注意力
                attn_out, _ = self.temporal_attention(lstm_out, lstm_out, lstm_out)
                lstm_feat = torch.mean(attn_out, dim=1)

                lstm_feat = self.lstm_fc(lstm_feat)

                # 静态特征分支
                static_feat = self.static_fc(static_feat)

                # 跨模态注意力融合
                lstm_feat_expanded = lstm_feat.unsqueeze(1)
                static_feat_expanded = static_feat.unsqueeze(1)

                fused_feat, _ = self.cross_attention(
                    lstm_feat_expanded,
                    static_feat_expanded,
                    static_feat_expanded
                )
                fused_feat = fused_feat.squeeze(1)

                # 共享骨干网络
                backbone_out = self.backbone(fused_feat)

                # 多头输出
                # 平滑输出+放大到[0,100]
                trade_score = self.head_trade(backbone_out) * 100
                finance_score = self.head_finance(backbone_out) * 100
                cooperation_score = self.head_cooperation(backbone_out) * 100

                return trade_score, finance_score, cooperation_score

        # 创建模型实例
        self.fusion_model = FusionModel(
            num_users=self.metadata['num_users'],
            static_dim=self.metadata['static_dim'],
            seq_dim=self.metadata['seq_dim'],
            max_seq_len=self.metadata['max_seq_len'],
            hidden_dim=self.metadata['hidden_dim']
        ).to(self.device)

        # 加载权重
        state_dict = torch.load(
            os.path.join(self.model_dir, "fusion_model.pth"),
            map_location=self.device
        )
        self.fusion_model.load_state_dict(state_dict)
        self.fusion_model.eval()
        print("✓ 融合模型加载完成")

    def predict_from_processed_files(self, static_path="processed/parents_static_features.csv",
                                     sequence_path="processed/sequence_parents.pkl",
                                     user_ids=None):
        """
        直接从processed文件夹加载数据进行预测
        参数:
        static_path: str，静态特征文件路径
        sequence_path: str，时序特征文件路径
        user_ids: list，指定要预测的用户ID列表，如果为None则预测所有用户
        返回:
        DataFrame，包含各维度评分和风险等级
        """
        print("从processed文件加载数据...")

        # 1. 加载静态特征
        static_df = pd.read_csv(static_path)
        static_df["user_id"] = static_df["user_id"].astype(str).replace("", np.nan)
        static_df = static_df.dropna(subset=["user_id"]).set_index("user_id")

        # 2. 加载时序特征
        with open(sequence_path, "rb") as f:
            raw_seq_dict = pickle.load(f)

        # 确保键为字符串
        seq_dict = {}
        for k, v in raw_seq_dict.items():
            str_k = str(k).strip()
            if str_k and v is not None and len(v) > 0:
                seq_dict[str_k] = v

        # 3. 找到共同用户
        static_ids = set(static_df.index)
        seq_ids = set(seq_dict.keys())
        common_ids = list(static_ids & seq_ids)

        # 4. 如果指定了用户ID，只预测这些用户
        if user_ids is not None:
            user_ids = [str(uid) for uid in user_ids]
            common_ids = [uid for uid in common_ids if uid in user_ids]

        if len(common_ids) == 0:
            raise ValueError("没有找到可预测的用户数据")

        print(f"找到 {len(common_ids)} 个可预测用户")

        # 5. 提取数据
        static_data = static_df.loc[common_ids]
        sequence_data = [seq_dict[uid] for uid in common_ids]

        # 6. 调用原有的预测方法
        return self.predict(static_data, sequence_data, common_ids)

    def predict(self, static_data, sequence_data, user_ids):
        """
        对数据进行评分预测
        参数:
        static_data: DataFrame，静态特征数据
        sequence_data: list of arrays，每个用户的时序数据，形状为(T, 6)
        user_ids: list，用户ID列表
        返回:
        DataFrame，包含各维度评分和风险等级
        """

        print(f"开始预测 {len(user_ids)} 个用户的信用评分...")

        # 1. 处理静态特征
        static_features = self._process_static_features(static_data)

        # 2. 处理时序特征
        seq_features = self._process_sequence_features(sequence_data)

        # 3. 处理用户ID
        encoded_users = self._encode_user_ids(user_ids)

        # 4. 生成LightGBM特征
        lgb_features = self._generate_lgb_features(static_features)

        # 5.  深度学习模型预测
        trade_scores, finance_scores, cooperation_scores = self._predict_with_fusion_model(
            encoded_users, seq_features, lgb_features
        )

        # 6.计算最终得分
        final_scores = 0.7 * trade_scores + 0.15 * finance_scores + 0.15 * cooperation_scores

        # 7.生成结果
        results = pd.DataFrame({
            'user_id': user_ids,
            'trade_score': trade_scores.round(2),
            'finance_score': finance_scores.round(2),
            'cooperation_score': cooperation_scores.round(2),
            'final_score': final_scores.round(2)
        })

        # 8. 添加风险等级
        # results = self._add_descriptions(results)

        print("✓ 预测完成")
        return results

    def _process_static_features(self, static_data):
        """处理静态特征"""
        # 从训练时保存的scaler中获取正确的顺序
        feature_order = list(self.static_scaler.feature_names_in_)

        # 用 scaler 里保存的列顺序来对齐数据
        processed_data = static_data.reindex(columns=feature_order).copy()

        # 数值化处理
        for col in feature_order:
            if col == "qcc_score_num":
                processed_data[col] = pd.to_numeric(processed_data[col], errors="coerce").fillna(60).clip(0, 100)
            else:
                processed_data[col] = pd.to_numeric(processed_data[col], errors="coerce").fillna(0)

        # 标准化
        scaled_features = self.static_scaler.transform(processed_data)
        return scaled_features

    def _process_sequence_features(self, sequence_data):
        """处理时序特征"""
        max_seq_len = self.metadata['max_seq_len']
        sequences = []

        for seq in sequence_data:
            if isinstance(seq, list):
                seq = np.array(seq)

            if seq.ndim != 2 or seq.shape[1] != 5:
                raise ValueError(f"时序数据格式错误，期望(T, 5)，当前{seq.shape}")

            # 截断或补零
            if seq.shape[0] > max_seq_len:
                seq_padded = seq[-max_seq_len:]  # 取最近的数据
            else:
                padding = np.zeros((max_seq_len - seq.shape[0], 5))
                seq_padded = np.vstack([padding, seq])  # 前方补零

            sequences.append(seq_padded)

        sequences = np.stack(sequences)

        # 标准化
        n_samples, n_timesteps, n_features = sequences.shape
        sequences_reshaped = sequences.reshape(-1, n_features)
        sequences_scaled = self.sequence_scaler.transform(sequences_reshaped)
        sequences_scaled = sequences_scaled.reshape(n_samples, n_timesteps, n_features)

        return sequences_scaled

    def _encode_user_ids(self, user_ids):
        """编码用户ID"""
        # 对于新用户ID，使用一个默认编码（比如0）
        encoded_ids = []
        for uid in user_ids:
            try:
                encoded_id = self.user_encoder.transform([str(uid)])[0]
            except ValueError:
                # 新用户ID，使用0作为默认值
                encoded_id = 0
            encoded_ids.append(encoded_id)

        return np.array(encoded_ids)

    def _generate_lgb_features(self, static_features):
        """生成LightGBM特征"""
        lgb_features = []

        for dim in ['trade', 'finance', 'cooperation']:
            # 叶子索引特征
            leaf_features = self.lgb_models[dim].predict(
                static_features, pred_leaf=True, num_iteration=self.lgb_models[dim].best_iteration
            )
            # 预测值特征
            pred_features = self.lgb_models[dim].predict(
                static_features, num_iteration=self.lgb_models[dim].best_iteration
            ).reshape(-1, 1)

            lgb_features.append(leaf_features)
            lgb_features.append(pred_features)

        return np.hstack(lgb_features)

    def _predict_with_fusion_model(self, encoded_users, seq_features, lgb_features):
        """使用融合模型预测"""
        # 转换为tensor
        user_tensor = torch.LongTensor(encoded_users).to(self.device)
        seq_tensor = torch.FloatTensor(seq_features).to(self.device)
        lgb_tensor = torch.FloatTensor(lgb_features).to(self.device)

        # 预测
        with torch.no_grad():
            trade_pred, finance_pred, cooperation_pred = self.fusion_model(
                user_tensor, seq_tensor, lgb_tensor
            )

        # 转换为numpy
        trade_scores = trade_pred.cpu().numpy().flatten()
        finance_scores = finance_pred.cpu().numpy().flatten()
        cooperation_scores = cooperation_pred.cpu().numpy().flatten()

        return trade_scores, finance_scores, cooperation_scores

    def _add_risk_levels(self, results):
        """
        按排名百分比划分风险等级（基于 POY_rank / FDY_rank 与 POY_total / FDY_total）：
          - 前30%：低风险（绿）
          - 30%~70%：中风险（黄）
          - 70%~100%：高风险（红）
          - 未参与某类别排名（rank 为 NaN）不视为“高风险”，而是视为“缺席”
          - 如果同时缺席两类 -> 直接高风险（红）
          - 如果仅参加一类 -> 以该类风险为准
          - 如果同时参加两类 -> 取更高风险（红 > 黄 > 绿）
        """

        res = results.copy()

        # 根据单个rank/total计算风险，但若rank缺失返回None（表示未参与这个类别）
        def _risk_from_rank(rank, total):
            if pd.isna(rank) or total is None or total == 0:
                return None  # 注意：不是直接返回高风险
            pct = float(rank) / float(total)
            if pct <= 0.30:
                return "低风险（绿）"
            elif pct <= 0.70:
                return "中风险（黄）"
            else:
                return "高风险（红）"

        # 生成POY/FDY的单类风险（可能为 None）
        res["POY风险"] = res.apply(lambda r: _risk_from_rank(r.get("POY_rank"), r.get("POY_total", 0)), axis=1)
        res["FDY风险"] = res.apply(lambda r: _risk_from_rank(r.get("FDY_rank"), r.get("FDY_total", 0)), axis=1)

        # 合并两个类的风险：如果两者皆空 则为高风险；若有一方存在则以该方为准；若两者都存在则取更高风险
        _order = {"低风险（绿）": 1, "中风险（黄）": 2, "高风险（红）": 3}

        def _merge_risk(row):
            p = row["POY风险"]
            f = row["FDY风险"]

            # 两类都没有排名 则为高风险
            if p is None and f is None:
                return "高风险（红）"
            # 只有POY存在
            if p is not None and f is None:
                return p
            # 只有FDY存在
            if p is None and f is not None:
                return f
            # 两者都存在 -> 取风险更高的那个
            return max([p, f], key=lambda x: _order.get(x, 3))

        res["风险等级"] = res.apply(_merge_risk, axis=1)

        # 打印分布便于验证
        try:
            print("风险等级分布（按排名划分）：")
            print(res["风险等级"].value_counts(dropna=False))
        except Exception:
            pass

        return res


def rank_by_product_type(results, static_path="processed/parents_static_features.csv"):
    """
    根据 product_type 对 final_score 进行 POY 和 FDY 分别排名
    排除 product_type 为空和 is_inventory_all_zero=1 的用户
    """
    # 加载静态特征，获取 product_type 和 is_inventory_all_zero
    static_df = pd.read_csv(static_path)
    static_df["user_id"] = static_df["user_id"].astype(str)

    # 合并到预测结果
    merged = results.merge(
        static_df[["user_id", "product_type", "user_name", "is_inventory_all_zero"]],
        on="user_id",
        how="left"
    )

    # 检查 product_type 是否为空
    merged["product_type"] = merged["product_type"].fillna("")
    merged["is_product_type_empty"] = merged["product_type"].str.strip() == ""

    # 过滤掉 product_type 为空和六个月内库存全为0的用户（不参与排名）
    merged["is_inventory_all_zero"] = merged["is_inventory_all_zero"].fillna(0).astype(int)
    eligible_for_ranking = merged[
        (merged["is_product_type_empty"] == 0) &
        (merged["is_inventory_all_zero"] == 0)
        ].copy()

    print(f"总用户数: {len(merged)}, 参与排名用户数: {len(eligible_for_ranking)}, "
          f"排除用户数: {len(merged) - len(eligible_for_ranking)}")

    # 定义两个容器存排名（仅使用符合条件的用户）
    poy_rank, fdy_rank = [], []

    for _, row in eligible_for_ranking.iterrows():
        uid, score, ptype = row["user_id"], row["final_score"], str(row["product_type"]).strip()

        if ptype == "POY":
            poy_rank.append((uid, score))
        elif ptype == "FDY":
            fdy_rank.append((uid, score))
        elif ptype == "POY，FDY":
            poy_rank.append((uid, score))
            fdy_rank.append((uid, score))

    # 转换为 DataFrame 并排名
    poy_df = pd.DataFrame(poy_rank, columns=["user_id", "final_score"])
    if len(poy_df) > 0:
        poy_df["POY_rank"] = poy_df["final_score"].rank(method="min", ascending=False).astype(int)
    else:
        poy_df["POY_rank"] = []
    poy_total = len(poy_df)

    fdy_df = pd.DataFrame(fdy_rank, columns=["user_id", "final_score"])
    if len(fdy_df) > 0:
        fdy_df["FDY_rank"] = fdy_df["final_score"].rank(method="min", ascending=False).astype(int)
    else:
        fdy_df["FDY_rank"] = []
    fdy_total = len(fdy_df)

    # 合并回总表
    ranked = merged.merge(poy_df[["user_id", "POY_rank"]], on="user_id", how="left")
    ranked = ranked.merge(fdy_df[["user_id", "FDY_rank"]], on="user_id", how="left")

    # 添加总数列
    ranked["POY_total"] = poy_total
    ranked["FDY_total"] = fdy_total

    return ranked

def example_usage():
    """使用示例"""
    # 1. 初始化预测器
    predictor = CreditScorePredictor()

    # 2. 预测所有用户（不做风险划分）
    print("=== 预测所有用户 ===")
    all_results = predictor.predict_from_processed_files()
    print(f"预测了 {len(all_results)} 个用户")
    print(all_results.head())

    # 3. 保存原始结果
    all_results.to_csv("final_results.csv", index=False, encoding="utf-8-sig")
    print("✓ 结果已保存至 final_results.csv")

    # 4. 按产品类型排名（排除库存全0的用户）
    ranked_results = rank_by_product_type(all_results)

    # 5. 基于排名划分风险等级
    ranked_results = predictor._add_risk_levels(ranked_results)

    # 6. 保存并推送
    ranked_results.to_csv("final_results_with_ranking.csv", index=False, encoding="utf-8-sig")
    print("✓ 已保存带排名和风险等级的结果到 final_results_with_ranking.csv")

    # 推送到 API
    ok = push_results_to_api(ranked_results, timeout=120)
    if not ok:
        raise SystemExit(2)
    return ranked_results


if __name__ == "__main__":
    results = example_usage()