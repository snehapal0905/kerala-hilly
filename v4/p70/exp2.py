"""Can we reach 70% precision and 70% recall on hilly villages? Leave-one-village-out over 24 villages."""
import warnings; warnings.filterwarnings('ignore')
import os, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import average_precision_score as AP
V4 = 'C:/Users/Sneha/Downloads/wayanad_final/v4/'; M = 'C:/Users/Sneha/Downloads/wayanad_final/final_model_geo/'
A = pd.read_csv(V4 + 'all.csv', low_memory=False)
F21 = ['px', 'base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'old_in', 'old_near', 'slope']
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
TS = pd.read_csv(V4 + 'ts/ts_features.csv'); TSF = [c for c in TS.columns if c.startswith('ts_')]
o = A[(A.test != 'HILL') & A.y.notna()].copy(); o['key'] = o.test + ':' + o.id; o['grp'] = 'other'
fl = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final2.csv'))[['id', 'final2']]
h = A[A.test == 'HILL'].drop(columns='y').merge(fl, on='id'); h = h[h.final2 != 'UNSURE'].copy(); h['y'] = h.final2.isin(['NEW', 'CLEARED']).astype(int); h['key'] = 'HILL:' + h.id; h['grp'] = 'hilly5'
D = pd.concat([o, h])[['key', 'id', 'village', 'grp', 'y'] + F21].merge(TS, on='key', how='left')
n = pd.read_csv(V4 + 'new5/outputs/cands.csv').merge(pd.read_csv(V4 + 'new5/outputs/labels_final.csv')[['id', 'final']].rename(columns={'final': 'label'}), on='id')
n = n[n.label != 'UNSURE'].copy(); n['y'] = n.label.isin(['NEW', 'CLEARED', 'EXTENSION']).astype(int); n['grp'] = 'new5'
n = n.merge(pd.read_csv(V4 + 'new5/outputs/ts_features.csv').rename(columns={'key': 'id'}), on='id', how='left'); n['key'] = 'NEW:' + n.id
D = pd.concat([D, n[D.columns]], ignore_index=True); D['y'] = D.y.astype(int)
D['vk'] = D.grp + ':' + D.village
print('labels', len(D), D.groupby('grp').y.agg(['size', 'sum']).to_dict())
med = D[TSF].median()
def fit(kind, X, y, s=0):
    if kind == 'rf': return RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(X, y)
    return ExtraTreesClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(X, y)
X5 = D[F5].fillna(0).values; XT = D[TSF].fillna(med).values; X21 = D[F21].fillna(0).values
S = {k: np.zeros(len(D)) for k in ['rf5_lovo', 'ts_lovo', 'et_5ts', 'et_21ts', 'rf_21ts']}
for v in D.vk.unique():
    te = (D.vk == v).values; tr = ~te; y = D.y.values[tr]
    S['rf5_lovo'][te] = np.mean([fit('rf', X5[tr], y, s).predict_proba(X5[te])[:, 1] for s in range(3)], 0)
    S['ts_lovo'][te] = fit('et', XT[tr], y).predict_proba(XT[te])[:, 1]
    S['et_5ts'][te] = fit('et', np.c_[X5, XT][tr], y).predict_proba(np.c_[X5, XT][te])[:, 1]
    S['et_21ts'][te] = fit('et', np.c_[X21, XT][tr], y).predict_proba(np.c_[X21, XT][te])[:, 1]
    S['rf_21ts'][te] = fit('rf', np.c_[X21, XT][tr], y).predict_proba(np.c_[X21, XT][te])[:, 1]
for k, v in S.items(): D[k] = v
rf5 = joblib.load(M + 'rf5.joblib'); D['rf5_fixed'] = np.mean([m.predict_proba(X5)[:, 1] for m in rf5], 0)
D['geo_lovo'] = np.sqrt(D.rf5_lovo * D.ts_lovo); D['geo_fixRF'] = np.sqrt(D.rf5_fixed * D.ts_lovo)
D.to_csv(V4 + 'p70/oof2.csv', index=False)
H = D[D.grp.isin(['hilly5', 'new5'])]
def pr(d, s, t):
    f = d[s] >= t; tp = (f & (d.y == 1)).sum(); return tp / max(f.sum(), 1), tp / d.y.sum(), int(tp), int((f & (d.y == 0)).sum())
D['ens'] = (D.geo_fixRF + D.et_21ts) / 2; H = D[D.grp.isin(['hilly5', 'new5'])]
cols = ['geo_fixRF', 'geo_lovo', 'et_5ts', 'et_21ts', 'rf_21ts', 'ens']
for g, d in [('hilly5+new5', H), ('hilly5', H[H.grp == 'hilly5']), ('new5', H[H.grp == 'new5'])]:
    print('\n==', g, 'n', len(d), 'real', d.y.sum())
    for s in cols:
        ts = np.arange(.05, .95, .01); best = max(ts, key=lambda t: min(pr(d, s, t)[:2])); p, r, tp, fp = pr(d, s, best)
        print(f'{s:10s} AP {AP(d.y, d[s]):.3f} | best balance t={best:.2f}: P {p:.0%} R {r:.0%} (TP {tp} FP {fp})')
# fair: threshold for each hilly/new5 village chosen on the OTHER hilly/new5 villages (maximise min(P,R))
print('\n== FAIR threshold (chosen on other hilly villages)')
for s in cols:
    tp = fp = fn = 0
    for v in H.vk.unique():
        o_ = H[H.vk != v]; t = max(np.arange(.05, .95, .01), key=lambda t: min(pr(o_, s, t)[:2])); d = H[H.vk == v]; f = d[s] >= t
        tp += (f & (d.y == 1)).sum(); fp += (f & (d.y == 0)).sum(); fn += (~f & (d.y == 1)).sum()
    print(f'{s:10s} TP {tp} FP {fp} FN {fn}  P {tp/(tp+fp):.0%} R {tp/(tp+fn):.0%}')
