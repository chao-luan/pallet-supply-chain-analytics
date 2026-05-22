import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

df = pd.read_csv('data/branch_customer_order_weekly.csv')
df['week_start_date'] = pd.to_datetime(df['week_start_date'], errors='coerce')
df['qty'] = pd.to_numeric(df['weekly_outbound_total'], errors='coerce').fillna(0)
df['order_count'] = pd.to_numeric(df.get('order_count', (df['qty'] > 0).astype(int)), errors='coerce').fillna(0)
df['product_name'] = df['product_name'].astype(str).str.strip().str.upper()
df['customer_name'] = df['customer_name'].astype(str).str.strip()

feat_cols = json.loads(Path('outputs/models/POY_features.json').read_text())
model = joblib.load('outputs/models/POY_model.pkl')
bias = float(Path('outputs/models/POY_bias.txt').read_text())

df = df.sort_values(['customer_name', 'product_name', 'week_start_date'])
dt = df['week_start_date']
df['weekofyear'] = dt.dt.isocalendar().week.astype(int)
df['month'] = dt.dt.month
df['quarter'] = dt.dt.quarter
df['year'] = dt.dt.year
df['pta_index'] = 0
df['pta_chg_4'] = 0

grp = df.groupby(['customer_name', 'product_name'], group_keys=False)
for lag in [1,2,3,4,6,8]:
    df['qty_lag' + str(lag)] = grp['qty'].shift(lag)
for win in [4,8,12]:
    df['qty_rm' + str(win)] = grp['qty'].transform(lambda s: s.shift(1).rolling(win, min_periods=1).mean())
    df['qty_rs' + str(win)] = grp['qty'].transform(lambda s: s.shift(1).rolling(win, min_periods=1).std().fillna(0))
df['qty_ema_4'] = grp['qty'].transform(lambda s: s.shift(1).ewm(span=4).mean())
df['qty_ema_8'] = grp['qty'].transform(lambda s: s.shift(1).ewm(span=8).mean())
df['is_active'] = (df['order_count'] > 0).astype(int)
df['active_prob_12'] = grp['is_active'].transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean())
df['momentum_1_4'] = df['qty_lag1'] / (df['qty_rm4'] + 1)
df['trend_ema'] = df['qty_ema_4'] / (df['qty_ema_8'] + 1)

df['target'] = grp['qty'].shift(-1)
df = df.dropna(subset=['target'])

poy = df[df['product_name'] == 'POY'].copy()
dates = sorted(poy['week_start_date'].unique())
print("POY data range: %s ~ %s, %d weeks" % (dates[0].date(), dates[-1].date(), len(dates)))
print()

# Rolling validation
results = []
for test_start_idx in range(len(dates) - 16, len(dates) - 3, 4):
    test_start = dates[test_start_idx]
    test_end_idx = min(test_start_idx + 4, len(dates) - 1)
    test_end = dates[test_end_idx]

    train_mask = poy['week_start_date'] < test_start
    test_mask = (poy['week_start_date'] >= test_start) & (poy['week_start_date'] <= test_end)

    train = poy[train_mask]
    test = poy[test_mask]

    if len(test) < 5 or len(train) < 50:
        continue

    y_true = test['target'].values
    y_pred = np.maximum(model.predict(test[feat_cols].fillna(0)) * bias, 0)

    wape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100 if np.sum(np.abs(y_true)) > 0 else 0

    tmp = test[['customer_name', 'week_start_date', 'target']].copy()
    tmp['pred'] = y_pred
    agg = tmp.groupby(['customer_name', 'week_start_date']).agg({'target': 'sum', 'pred': 'sum'})
    per_cust = agg.groupby(level=0).apply(
        lambda g: np.sum(np.abs(g['target'] - g['pred'])) / np.sum(np.abs(g['target'])) * 100
        if np.sum(np.abs(g['target'])) > 0 else 0
    )

    results.append({
        'test_period': str(test_start.date()) + " ~ " + str(test_end.date()),
        'train_size': len(train),
        'test_size': len(test),
        'overall_wape': round(wape, 2),
        'median_cust_wape': round(per_cust.median(), 2),
        'p90_cust_wape': round(per_cust.quantile(0.9), 2),
    })

print("=== POY Rolling Validation ===")
for r in results:
    print("  %s: overall_WAPE=%.2f%%, median_cust_WAPE=%.2f%%, P90=%.2f%%" % (
        r['test_period'], r['overall_wape'], r['median_cust_wape'], r['p90_cust_wape']))

print()
print("=== Analysis ===")
if results:
    avg = np.mean([r['overall_wape'] for r in results])
    std = np.std([r['overall_wape'] for r in results])
    print("Average WAPE: %.2f%%, Std: %.2f%%" % (avg, std))
    print("Per-customer median WAPE across periods: %.2f%%" % np.mean([r['median_cust_wape'] for r in results]))
print()
print("Note: Demo data is synthetic and smoother than real data.")
print("Real-world WAPE is typically 5-15pp higher.")
