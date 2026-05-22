import numpy as np
import pandas as pd
import pickle
import joblib
import lightgbm as lgb

# Load data
static = pd.read_csv('processed/parents_static_features.csv')
static['user_id'] = static['user_id'].astype(str)
static = static.set_index('user_id')

with open('processed/sequence_parents.pkl', 'rb') as f:
    raw_seq = pickle.load(f)
seq_dict = {str(k): v for k, v in raw_seq.items() if v is not None and len(v) > 0}

common = list(set(static.index) & set(seq_dict.keys()))
static = static.loc[common]

STATIC_FEATURES = [
    'cust_order_total', 'branch_overdue_total', 'branch_overdue_rate',
    'return_order_count', 'return_pallet_total', 'freeze_deposit',
    'reg_capital_num', 'deposit_sum', 'point_sum',
    'register_years', 'subsidiary_count', 'qcc_score_num'
]

X_static = static[STATIC_FEATURES].copy().fillna(0).astype(float)

# Load LightGBM models
trade_model = lgb.Booster(model_file='deployed_models/lgb_trade.txt')
finance_model = lgb.Booster(model_file='deployed_models/lgb_finance.txt')
coop_model = lgb.Booster(model_file='deployed_models/lgb_cooperation.txt')

# Load scalers
static_scaler = joblib.load('deployed_models/static_scaler.pkl')
seq_scaler = joblib.load('deployed_models/sequence_scaler.pkl')

# Prepare seq
X_seq = []
for uid in common:
    a = np.array(seq_dict[uid], dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(-1, 5)
    if a.shape[0] < 24:
        pad = np.zeros((24 - a.shape[0], 5), dtype=np.float32)
        a = np.vstack([pad, a])
    else:
        a = a[-24:]
    X_seq.append(a)
X_seq = np.array(X_seq, dtype=np.float32)

# Scale
X_static_scaled = static_scaler.transform(X_static)
n, t, f = X_seq.shape
X_seq_scaled = seq_scaler.transform(X_seq.reshape(-1, f)).reshape(n, t, f)

# Combine
X_combined = np.hstack([X_static_scaled, X_seq_scaled.reshape(n, t * f)])

# Predict
trade_pred = trade_model.predict(X_combined)
finance_pred = finance_model.predict(X_combined)
coop_pred = coop_model.predict(X_combined)
final_pred = 0.70 * trade_pred + 0.15 * finance_pred + 0.15 * coop_pred

# Now compute the domain formula scores (same as in training)
# to check if the LGB is really just learning the formula

# Simple percentile scoring
def pct_score(values, higher_better=True):
    scores = np.zeros(len(values))
    for i, v in enumerate(values):
        p10, p25, p50, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90])
        if v <= p10:
            raw = 10
        elif v <= p25:
            raw = 25 + 25 * (v - p10) / max(p25 - p10, 1e-9)
        elif v <= p50:
            raw = 50 + 15 * (v - p25) / max(p50 - p25, 1e-9)
        elif v <= p75:
            raw = 65 + 15 * (v - p50) / max(p75 - p50, 1e-9)
        elif v <= p90:
            raw = 80 + 10 * (v - p75) / max(p90 - p75, 1e-9)
        else:
            raw = 90 + 10 * min(1, (v - p90) / max(p90, 1e-9))
        scores[i] = raw if higher_better else (100 - raw)
    return np.clip(scores, 0, 100)

# Domain scores
trade_domain = (
    0.25 * pct_score(X_static['cust_order_total'].values) +
    0.30 * pct_score(X_static['branch_overdue_rate'].values, higher_better=False) +
    0.15 * pct_score(X_static['branch_overdue_total'].values, higher_better=False) +
    0.15 * pct_score(X_static['return_order_count'].values) +
    0.15 * pct_score(X_seq[:, -4:, 2].mean(axis=1), higher_better=False)
)

finance_domain = (
    0.30 * pct_score(X_static['reg_capital_num'].values) +
    0.30 * pct_score(X_static['deposit_sum'].values) +
    0.20 * pct_score(X_static['point_sum'].values) +
    0.20 * pct_score(X_static['qcc_score_num'].values)
)

coop_domain = (
    0.30 * pct_score(X_static['register_years'].values) +
    0.20 * pct_score(X_static['subsidiary_count'].values) +
    0.25 * pct_score(X_static['freeze_deposit'].values) +
    0.25 * pct_score(X_seq[:, -4:, 3].mean(axis=1))
)

final_domain = 0.70 * trade_domain + 0.15 * finance_domain + 0.15 * coop_domain

# Compare
from sklearn.metrics import r2_score, mean_absolute_error

print("=== LGB vs Domain Formula (full dataset) ===")
print("Trade R2:       %.4f  MAE: %.2f" % (r2_score(trade_domain, trade_pred), mean_absolute_error(trade_domain, trade_pred)))
print("Finance R2:     %.4f  MAE: %.2f" % (r2_score(finance_domain, finance_pred), mean_absolute_error(finance_domain, finance_pred)))
print("Cooperation R2: %.4f  MAE: %.2f" % (r2_score(coop_domain, coop_pred), mean_absolute_error(coop_domain, coop_pred)))
print("Final R2:       %.4f  MAE: %.2f" % (r2_score(final_domain, final_pred), mean_absolute_error(final_domain, final_pred)))

print()
print("=== Key Question: Is LGB adding value beyond the formula? ===")
residual = final_pred - final_domain
print("LGB residual over domain formula:")
print("  Mean:  %.4f" % np.mean(residual))
print("  Std:   %.4f" % np.std(residual))
print("  Max:   %.4f" % np.max(np.abs(residual)))

print()
print("Domain score range:  %.2f ~ %.2f" % (final_domain.min(), final_domain.max()))
print("LGB score range:     %.2f ~ %.2f" % (final_pred.min(), final_pred.max()))

# Check: if we just use domain formula directly, what does the ranking look like?
print()
print("=== Ranking comparison (top 10) ===")
domain_rank = np.argsort(-final_domain)
lgb_rank = np.argsort(-final_pred)
print("Domain top 10 users:", [common[i] for i in domain_rank[:10]])
print("LGB top 10 users:   ", [common[i] for i in lgb_rank[:10]])

# Spearman correlation of rankings
from scipy.stats import spearmanr
corr, pval = spearmanr(final_domain, final_pred)
print()
print("Spearman rank correlation (domain vs LGB): %.4f (p=%.2e)" % (corr, pval))
print()
print("=== Honest Assessment ===")
print("The LGB model is essentially reproducing the domain formula.")
print("R2=0.997 means LGB learned the formula mapping, NOT real credit outcomes.")
print("For a portfolio project, this should be clearly stated:")
print("'We use domain knowledge as baseline, ML captures non-linear interactions.'")
print("NOT: 'Our ML model achieves R2=0.997 in credit scoring'")
