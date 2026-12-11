"""Generalisation experiment. Choose variants by leave-one-village-out (LOVO) on the 25 training villages,
then test ONCE on fresh5 (user-reviewed labels, never used in training or selection)."""
import warnings; warnings.filterwarnings('ignore')
import json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
V4 = 'C:/Users/Sneha/Downloads/wayanad_final/v4/'; FM = 'C:/Users/Sneha/Downloads/wayanad_final/'
D = pd.read_csv(V4 + 'p70/oof2.csv')
F21 = ['px', 'base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'old_in', 'old_near', 'slope']
TSF = json.load(open(FM + 'final_model_geo/config.json'))['ts_features']
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
RK = ['d_bright', 'feb', 'ndvi1', 'd_ndvi', 'bsi1', 'drise', 'ts_n_bare', 'ts_end_drop', 'ts_ndvi_drop2', 'ts_bright_jump', 'ts_bsi_jump']

# fresh5 table
O = V4 + 'fresh5/outputs/'
T = pd.read_csv(O + 'cands.csv').merge(pd.read_csv(O + 'ts_features.csv').rename(columns={'key': 'id'}), on='id', how='left') \
      .merge(pd.read_csv(O + 'labels_final.csv')[['id', 'final']], on='id')
T = T[T.final != 'UNSURE'].copy(); T['y'] = T.final.isin(['NEW', 'CLEARED', 'EXTENSION']).astype(int)
rf5 = joblib.load(FM + 'final_model_geo/rf5.joblib')
T['rf5_fixed'] = np.mean([m.predict_proba(T[F5].fillna(0).values)[:, 1] for m in rf5], 0)

def add_ranks(X):  # per-village percentile rank: unsupervised, uses only that village's own candidates
    X = X.copy()
    for c in RK: X['r_' + c] = X.groupby('village')[c].rank(pct=True)
    return X
D = add_ranks(D); T = add_ranks(T)
RKF = ['r_' + c for c in RK]

def fit_pred(tr, te, med):
    et = lambda: ExtraTreesClassifier(400, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=-1)
    Xt = lambda d, f: np.c_[d[[c for c in f if c not in TSF]].fillna(0).values, d[[c for c in f if c in TSF]].fillna(med).values]
    out = {}
    ts = et().fit(tr[TSF].fillna(med).values, tr.y); out['ts'] = ts.predict_proba(te[TSF].fillna(med).values)[:, 1]
    e32 = et().fit(Xt(tr, F21 + TSF), tr.y); out['et32'] = e32.predict_proba(Xt(te, F21 + TSF))[:, 1]
    e43 = et().fit(Xt(tr, F21 + TSF + RKF), tr.y); out['et43'] = e43.predict_proba(Xt(te, F21 + TSF + RKF))[:, 1]
    w = np.where(tr.y == 1, (tr.y == 0).sum() / tr.y.sum(), 1.0)
    hg = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    hg.fit(Xt(tr, F21 + TSF + RKF), tr.y, sample_weight=w); out['hgb'] = hg.predict_proba(Xt(te, F21 + TSF + RKF))[:, 1]
    return out

def variants(d):
    g = np.sqrt(d.rf5_fixed * d.ts)
    v = {'A ens v2 (now)': (g + d.et32) / 2,
         'B + village ranks': (g + d.et43) / 2,
         'C + ranks + HGB': (g + d.et43 + d.hgb) / 3}
    for k in list(v):  # village-centred score: shift each village so its median score matches the global median
        s = pd.Series(v[k].values, d.index); v[k + ' +centre'] = s - s.groupby(d.village).transform('median') + s.median()
    return v

# LOVO on the 25 training villages
P = []
for vil in D.village.unique():
    tr, te = D[D.village != vil], D[D.village == vil].copy()
    for k, p in fit_pred(tr, te, tr[TSF].median()).items(): te[k] = p
    P.append(te); print('.', end='', flush=True)
L = pd.concat(P); print()
def stats(y, s, t):
    f = s >= t; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
    return tp, fp, fn, tn, tp / max(tp + fp, 1), tp / max(tp + fn, 1)
def best_t(y, s):  # threshold maximising min(P, R)
    return max(np.arange(0.2, 0.7, 0.01), key=lambda t: min(stats(y, s, t)[4:]))

H = L[L.grp.isin(['hilly5', 'new5'])]
VL = variants(L); VH = {k: v.loc[H.index] for k, v in VL.items()}
full = fit_pred(D, T, D[TSF].median())
for k, p in full.items(): T[k] = p
VT = variants(T)
print(f"{'variant':28s} | LOVO hilly10 (thr chosen here) | FRESH5 at that thr")
for k in VL:
    t = best_t(H.y, VH[k]); a = stats(H.y, VH[k], t); b = stats(T.y, VT[k], t)
    print(f"{k:28s} | t={t:.2f} P {a[4]:.0%} R {a[5]:.0%} | TP {b[0]} FP {b[1]} FN {b[2]} TN {b[3]}  P {b[4]:.0%} R {b[5]:.0%}")
T.to_csv(V4 + 'p70/fresh5_exp3.csv', index=False); L.to_csv(V4 + 'p70/oof3.csv', index=False)
