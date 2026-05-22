import numpy as np

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred))
    safe = np.where(denom == 0, 1, denom)
    return float(100 * np.mean(2.0 * np.abs(y_pred - y_true) / safe))
