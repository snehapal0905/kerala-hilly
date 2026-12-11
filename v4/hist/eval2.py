"""Common fair evaluation for new feature sets.
Second model = ExtraTrees on a feature set, trained leave-one-village-out over 19 villages (680 Test1-3 labels + 839 hilly final labels).
Final score = sqrt(RF5 deployed x second model). Metrics:
  HILL: AP, and TP/FP when the threshold is picked on the other 4 hilly villages with FP capped at RF5@0.35 (fair).
  T2+T3 (10 villages, deployed RF5 never trained on them): AP, TP at the same FP as RF5@0.35.
usage: python eval2.py  (feature sets defined in FS below)"""
import os, sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score as APS
H = os.path.dirname(os.path.abspath(__file__)); V4 = os.path.dirname(H); W = os.path.dirname(V4)
A = pd.read_csv(os.path.join(V4, 'all.csv'), low_memory=False); A['key'] = A.test + ':' + A.id
FL = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final.csv'))[['id', 'final', 'rf5']]
Hh = A[A.test == 'HILL'].drop(columns='y').merge(FL, on='id'); Hh = Hh[Hh.final != 'UNSURE'].copy(); Hh['y'] = Hh.final.isin(['NEW', 'CLEARED']).astype(int)
P = pd.concat([A[(A.test != 'HILL') & A.y.notna()].assign(hill=0), Hh.assign(hill=1)], ignore_index=True)
# deployed RF5 for T2/T3 (and T1, in-sample there) from the labels files
R = []
for T, p in [('T1', 'v3'), ('T2', 'v3b'), ('T3', 'v3c')]:
    L = pd.read_csv(os.path.join(W, p, 'outputs', 'labels.csv'))
    if 'rf5' in L: R.append(pd.DataFrame({'key': T + ':' + L.id, 'rf5_dep': L.rf5}))
R = pd.concat(R).drop_duplicates('key'); P = P.merge(R, on='key', how='left'); P['rf5_dep'] = P.rf5_dep.fillna(P.rf5)
def add(path, prefix=None):
    global P
    if os.path.exists(path):
        X = pd.read_csv(path); P = P.merge(X, on='key', how='left')
add(os.path.join(V4, 'ts', 'ts_features.csv'))
O = pd.read_csv(os.path.join(V4, 'opera', 'opera_raw.csv'))
OP = pd.DataFrame({'key': O.key, 'op_anom25': O.VEG_ANOM_MAX_2025_mean, 'op_anom25_max': O.VEG_ANOM_MAX_2025_max, 'op_any25': O.any_2025_mean, 'op_any25_max': O.any_2025_max,
                   'op_dur25': O.VEG_DIST_DUR_2025_mean, 'op_conf25': O.VEG_DIST_CONF_2025_mean, 'op_cnt25': O.VEG_DIST_COUNT_2025_mean, 'op_gen25': O.GEN_ANOM_MAX_2025_mean,
                   'op_any24': O.any_2024_mean, 'op_anom24': O.VEG_ANOM_MAX_2024_mean})
P = P.merge(OP, on='key', how='left')
add(os.path.join(H, 'harm_features.csv'))
y = P.y.values.astype(int); V = P.village.values; VS = sorted(set(V)); hm = (P.hill == 1).values; ind = P.test.isin(['T2', 'T3']).values
TS = [c for c in P.columns if c.startswith('ts_')]; OPF = [c for c in P.columns if c.startswith('op_')]; HF = [c for c in P.columns if c.startswith('hm_')]
FS = {'TS (current)': TS, 'TS + OPERA': TS + OPF}
if HF: FS.update({'HARM': HF, 'TS + HARM': TS + HF, 'TS + HARM + OPERA': TS + HF + OPF})
if len(sys.argv) > 1: FS = {k: v for k, v in FS.items() if k in sys.argv[1:] or k == 'TS (current)'}
def run(name, seed=0):
    X = P[FS[name]].values.astype(float); p = np.zeros(len(P))
    for v in VS:
        te = V == v
        m = make_pipeline(SimpleImputer(strategy='median'), ExtraTreesClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=seed, n_jobs=1)).fit(X[~te], y[~te])
        p[te] = m.predict_proba(X[te])[:, 1]
    return name, p
def fair_hill(s):
    d = P[hm].assign(s=s[hm]); F = np.zeros(len(d), bool)
    for v in d.village.unique():
        tr = d[d.village != v]; cap = ((tr.y == 0) & (tr.rf5_dep >= .35)).sum()
        c = np.sort(tr.s.unique()); t = min(x for x in c if ((tr.y == 0) & (tr.s >= x)).sum() <= cap)
        F[(d.village == v).values] = d.s[d.village == v] >= t
    return int(((d.y == 1) & F).sum()), int(((d.y == 0) & F).sum())
def at_fp(yv, s, cap):
    o = np.argsort(-s); fp = np.cumsum(1 - yv[o]); tp = np.cumsum(yv[o]); i = np.where(fp <= cap)[0].max(); return int(tp[i])
if __name__ == '__main__':
    out = Parallel(n_jobs=min(len(FS), 8))(delayed(run)(n) for n in FS)
    rows = []; OOF = P[['key', 'village', 'test', 'hill', 'y', 'rf5_dep']].copy()
    capI = int(((P.y[ind] == 0) & (P.rf5_dep[ind] >= .35)).sum())
    rows.append(dict(model='RF5 alone', H_AP=APS(y[hm], P.rf5_dep[hm]), H_fair_TP_FP=fair_hill(P.rf5_dep.values), I_AP=APS(y[ind], P.rf5_dep[ind]), I_TP_at_RF5_FP=at_fp(y[ind], P.rf5_dep.values[ind], capI)))
    for n, p in out:
        g = np.sqrt(P.rf5_dep.values * p); OOF[n] = p
        rows.append(dict(model='geo RF5 x ' + n, H_AP=APS(y[hm], g[hm]), H_fair_TP_FP=fair_hill(g), I_AP=APS(y[ind], g[ind]), I_TP_at_RF5_FP=at_fp(y[ind], g[ind], capI),
                         H_AP_alone=APS(y[hm], p[hm])))
    D = pd.DataFrame(rows); print('independent T2+T3 RF5@0.35 FP =', capI, ' TP =', int(((P.y[ind] == 1) & (P.rf5_dep[ind] >= .35)).sum()))
    pd.set_option('display.width', 200); print(D.round(3).to_string(index=False))
    OOF.to_csv(os.path.join(H, 'eval2_oof.csv'), index=False); D.to_csv(os.path.join(H, 'eval2.csv'), index=False)
