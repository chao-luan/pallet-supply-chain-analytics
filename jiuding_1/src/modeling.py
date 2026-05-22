import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, precision_score, recall_score, f1_score

class TwoStageLGBM:
    """
    第一阶段：分类（是否有订单）
    第二阶段：回归（数量，基于正样本）
    """
    def __init__(self, random_state: int = 2024,
                 clf_params: Dict[str, Any] = None,
                 reg_params: Dict[str, Any] = None):
        self.random_state = random_state
        self.clf_params = clf_params or {}
        self.reg_params = reg_params or {}
        self.clf = LGBMClassifier(random_state=random_state, **self.clf_params)
        self.reg = LGBMRegressor(random_state=random_state, **self.reg_params)

    def fit(self, X: pd.DataFrame, y_cls: pd.Series,
            y_reg: pd.Series, X_reg: pd.DataFrame):
        # 分类器
        self.clf.fit(X, y_cls)
        # 回归器（仅正样本）
        if len(X_reg) and len(y_reg):
            self.reg.fit(X_reg, y_reg)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(X)[:, 1] if hasattr(self.clf, "predict_proba") else self.clf.predict(X)
        return np.clip(p, 0.0, 1.0)

    def predict_two_stage(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        prob = self.predict_proba(X)
        has_order = (prob >= threshold).astype(int)
        # 回归预测
        reg_pred = np.zeros(len(X), dtype=float)
        if hasattr(self.reg, "predict"):
            try:
                reg_pred = self.reg.predict(X)
            except Exception:
                reg_pred = np.zeros(len(X), dtype=float)
        pred = np.where(has_order == 1, np.maximum(reg_pred, 0.0), 0.0)
        return pred

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(dict(clf=self.clf, reg=self.reg), f)

    def load(self, path: str):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.clf = obj["clf"]
        self.reg = obj["reg"]
        return self

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                         y_true_cls: np.ndarray, y_prob: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))

    mask_nz = (y_true > 0)
    if mask_nz.any():
        mape = float(np.mean(np.abs((y_pred[mask_nz] - y_true[mask_nz]) / y_true[mask_nz])) * 100.0)
    else:
        mape = float("nan")

    # 分类 @0.5
    thr = 0.5
    yhat = (y_prob >= thr).astype(int)
    prec = float(precision_score(y_true_cls, yhat, zero_division=0))
    rec  = float(recall_score(y_true_cls, yhat, zero_division=0))
    f1   = float(f1_score(y_true_cls, yhat, zero_division=0))

    return dict(
        rmse=rmse, mae=mae, mape_on_nonzero=mape,
        precision_at_0p5=prec, recall_at_0p5=rec, f1_at_0p5=f1
    )
