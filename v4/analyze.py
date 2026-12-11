"""After compare.py and cnn.py: summary tables, village-bootstrap CI, steep subset, importance, forward selection. -> an_*.csv, summary.json"""
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
from sklearn.inspection import permutation_importance
from compare import L, HL, y, yh, M, FS, metr, DW, S2, S1, CTX, DWX, TER, ESIM, EPC
G = pd.read_csv('res_grid.csv'); C = pd.read_csv('res_cnn.csv'); R = pd.concat([G, C], ignore_index=True); R.to_csv('an_all_results.csv', index=False)
O = pd.read_parquet('oof_grid.parquet'); OC = pd.read_parquet('oof_cnn.parquet'); H = pd.read_parquet('hill_grid.parquet'); HC = pd.read_parquet('hill_cnn.parquet')
for c in OC.columns[:-1]: O[f'{R.loc[R.model == c, "features"].iloc[0]}|{c}'] = OC[c].values; H[f'{R.loc[R.model == c, "features"].iloc[0]}|{c}'] = HC[c].values
T = pd.read_csv('village_terrain.csv').set_index('name').slope
rng = np.random.default_rng(0)
def boot(p, yy, vil, n=1000):  # resample villages
    vs = np.unique(vil); idx = {v: np.where(vil == v)[0] for v in vs}; out = []
    for _ in range(n):
        j = np.concatenate([idx[v] for v in rng.choice(vs, len(vs))])
        if yy[j].sum() > 0: out.append(AP(yy[j], p[j]))
    return np.percentile(out, [5, 95])
keys = [f'{a}|{b}' for a, b in zip(R.features, R.model)]
steepL = L.village.map(T).values >= 7; steepH = HL.village.map(T).values >= 7
rows = []
for k in keys:
    p, ph = O[k].values, H[k].values
    lo, hi = boot(p, y, L.village.values); hlo, hhi = boot(ph, yh, HL.village.values)
    ys = np.r_[y[steepL], yh[steepH]]; ps = np.r_[p[steepL], ph[steepH]]
    rows.append(dict(key=k, AP_lo=lo, AP_hi=hi, H_AP_lo=hlo, H_AP_hi=hhi, steep_AP=AP(ys, ps), steep_n=len(ys), steep_pos=int(ys.sum())))
B = pd.DataFrame(rows); R['key'] = keys; R = R.merge(B, on='key'); R['combined'] = (R.AP + R.H_AP) / 2
R.round(3).to_csv('an_all_results.csv', index=False)
# per-village for a few key models
pick = ['RF5 (current 5)|Random Forest', 'RF5 (current 5)|Logistic L1']
best = R.sort_values('combined', ascending=False).key.iloc[0]; pick += [best]
pv = []
for k in dict.fromkeys(pick):
    for v, g in pd.concat([pd.DataFrame({'v': L.village, 'y': y, 'p': O[k]}), pd.DataFrame({'v': HL.village, 'y': yh, 'p': H[k]})]).groupby('v'):
        f = g.p >= .5; pv.append(dict(key=k, village=v, slope=T[v], n=len(g), pos=int(g.y.sum()), flagged=int(f.sum()), TP=int((f & (g.y == 1)).sum()), AP=AP(g.y, g.p) if 0 < g.y.sum() < len(g) else np.nan))
pd.DataFrame(pv).round(3).to_csv('an_per_village.csv', index=False)
print(R.sort_values('combined', ascending=False).head(15)[['features', 'model', 'AP', 'AP_lo', 'AP_hi', 'H_AP', 'H_AP_lo', 'H_AP_hi', 'steep_AP']].to_string(index=False))
