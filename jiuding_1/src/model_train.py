import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from lightgbm import LGBMRegressor
from .evaluate import rmse, mae, smape

class GlobalLGBM:
    def __init__(self, params: dict):
        self.params = params.copy()
        self.model = LGBMRegressor(**self.params)
        self.cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.fitted = False
        self.feature_names_ = None

    def _prepare(self, df: pd.DataFrame):
        feat_cols = [
            "lag_1","lag_2","roll_mean_3","roll_std_3",
            "weekly_cust_order_total","weekly_return_pallet_total","net_pallet_change",
            "weekofyear","month","is_holiday_week",
            "reg_capital","register_years",
            "customer_name","product_name"
        ]
        X = df[feat_cols].copy()
        y = df["weekly_outbound_total"].values.astype(float)
        if not self.fitted:
            X[["customer_name","product_name"]] = self.cat_enc.fit_transform(X[["customer_name","product_name"]])
        else:
            X[["customer_name","product_name"]] = self.cat_enc.transform(X[["customer_name","product_name"]])
        # 保存特征名顺序（训练后用于重要性图）
        self.feature_names_ = list(X.columns)
        return X, y

    def fit(self, df: pd.DataFrame, test_weeks: int = 8, random_state: int = 2024):
        max_week = df["week_start_date"].max()
        split_date = max_week - pd.Timedelta(weeks=test_weeks)
        train_df = df[df["week_start_date"] <= split_date]
        test_df  = df[df["week_start_date"] >  split_date]

        X_train, y_train = self._prepare(train_df)
        self.fitted = True
        X_test, y_test = self._prepare(test_df)

        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        metrics = {
            "rmse": rmse(y_test, preds),
            "mae": mae(y_test, preds),
            "smape": smape(y_test, preds)
        }
        return metrics, test_df.assign(prediction=preds)

    def predict_next_week(self, df_latest: pd.DataFrame) -> pd.DataFrame:
        X_latest, _ = self._prepare(df_latest)
        preds = self.model.predict(X_latest)
        return df_latest[["customer_name","product_name","week_start_date"]].assign(prediction=preds)

    def export_feature_importance(self, save_png: str, top_k: int = 20):
        import matplotlib.pyplot as plt
        import numpy as np
        import os
        try:
            importances = self.model.feature_importances_
        except Exception:
            return False
        names = np.array(self.feature_names_)
        order = np.argsort(importances)[::-1][:top_k]
        plt.figure(figsize=(8, max(4, int(top_k*0.4))))
        plt.barh(range(len(order)), importances[order][::-1])
        plt.yticks(range(len(order)), names[order][::-1])
        plt.xlabel("Feature Importance")
        plt.title("LightGBM Feature Importance (top {})".format(top_k))
        os.makedirs(Path(save_png).parent, exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_png, dpi=150)
        plt.close()
        return True


# ---------- LSTM（可选） ----------
import torch
from torch import nn

class LSTMDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, seq_len: int = 8):
        self.seq_len = seq_len
        self.samples = []
        custs = {v:i for i,v in enumerate(df['customer_name'].unique())}
        prods = {v:i for i,v in enumerate(df['product_name'].unique())}
        df = df.copy()
        df['cust_id'] = df['customer_name'].map(custs)
        df['prod_id'] = df['product_name'].map(prods)
        for (c,p), g in df.groupby(['customer_name','product_name']):
            g = g.sort_values('week_start_date').reset_index(drop=True)
            arr = g[[
                'weekly_outbound_total','lag_1','lag_2','roll_mean_3','roll_std_3',
                'weekly_cust_order_total','weekly_return_pallet_total','net_pallet_change',
                'weekofyear','month','is_holiday_week','cust_id','prod_id',
                'reg_capital','register_years']].values.astype('float32')
            y = g['weekly_outbound_total'].values.astype('float32')
            for i in range(len(g)-seq_len):
                self.samples.append((arr[i:i+seq_len], y[i+seq_len]))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(y)

class SimpleLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(1)

class GlobalLSTM:
    def __init__(self, seq_len: int = 8, epochs: int = 30, lr: float = 1e-3, batch: int = 64, device: str=None):
        self.seq_len = seq_len
        self.epochs = epochs
        self.lr = lr
        self.batch = batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.input_dim = None

    def fit(self, df: pd.DataFrame, test_weeks: int = 8):
        max_week = df["week_start_date"].max()
        split_date = max_week - pd.Timedelta(weeks=test_weeks)
        train_df = df[df["week_start_date"] <= split_date]
        test_df  = df[df["week_start_date"] >  split_date]

        feat_cols = [
            'weekly_outbound_total','lag_1','lag_2','roll_mean_3','roll_std_3',
            'weekly_cust_order_total','weekly_return_pallet_total','net_pallet_change',
            'weekofyear','month','is_holiday_week','reg_capital','register_years'
        ]
        self.input_dim = len(feat_cols) + 2  # + cust_id, prod_id

        train_ds = LSTMDataset(train_df, seq_len=self.seq_len)
        test_ds  = LSTMDataset(test_df,  seq_len=self.seq_len)
        if len(train_ds) == 0 or len(test_ds) == 0:
            return {"rmse": np.inf, "mae": np.inf, "smape": np.inf}, test_df.assign(prediction=np.nan)

        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=self.batch, shuffle=True)
        test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=self.batch, shuffle=False)

        self.model = SimpleLSTM(self.input_dim).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        for _ in range(self.epochs):
            self.model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                opt.zero_grad(); loss.backward(); opt.step()

        self.model.eval(); preds=[]; trues=[]
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(self.device)
                pred = self.model(xb).cpu().numpy()
                preds.append(pred); trues.append(yb.numpy())
        preds = np.concatenate(preds) if preds else np.array([])
        trues = np.concatenate(trues) if trues else np.array([])
        if len(preds)==0:
            return {"rmse": np.inf, "mae": np.inf, "smape": np.inf}, test_df.assign(prediction=np.nan)
        metrics = {"rmse": rmse(trues, preds), "mae": mae(trues, preds), "smape": smape(trues, preds)}
        test_out = test_df.tail(len(preds)).copy().assign(prediction=preds)
        return metrics, test_out
