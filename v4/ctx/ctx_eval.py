"""Do context features (Open Buildings Temporal + neighbouring candidates) help, esp. under tree cover?
Same fair test as ts_eval: leave-one-village-out over 19 villages. -> ctx_eval.csv, ctx_oof.csv"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score as APS, precision_recall_curve
H = os.path.dirname(os.path.abspath(__file__)); V4 = os.path.dirname(H)
A0 = pd.read_csv(os.path.join(V4, 'all.csv'), low_memory=False); A0['key'] = A0.test + ':' + A0.id
# neighbour features from ALL candidates (labelled or not): how many other candidate patches within 150 / 300 m, and their mean drise
xy = np.c_[A0.lon.values * 111320 * np.cos(np.radians(10)), A0.lat.values * 110540]
nb = {}
for v, g in A0.groupby('village'):
    idx = g.index.values; P_ = xy[idx]; D = np.sqrt(((P_[:, None] - P_[None]) ** 2).sum(-1)); np.fill_diagonal(D, 1e9)
    dr = A0.loc[idx, 'drise'].values
    for k, i in enumerate(idx):
        m3 = D[k] < 300
        nb[A0.key[i]] = dict(nb_150=(D[k] < 150).sum(), nb_300=m3.sum(), nb_dr300=dr[m3].mean() if m3.any() else 0, nb_dist=D[k].min())
NB = pd.DataFrame.from_dict(nb, orient='index').rename_axis('key').reset_index()
R = pd.read_csv(os.path.join(H, 'ctx_raw.csv'))
W = R.pivot_table(index='key', columns='region', values=['p23_mean', 'p20_mean', 'c23_sum', 'c20_sum'])
W.columns = [f'{a}_{b}' for a, b in W.columns]; W = W.reset_index()
CT = pd.DataFrame({'key': W.key, 'ob_in': W.p23_mean_in, 'ob_r100': W.p23_mean_r100, 'ob_r300': W.p23_mean_r300,
                   'ob_n300': W.c23_sum_b300 / 16, 'ob_grow300': (W.c23_sum_b300 - W.c20_sum_b300) / 16, 'ob_grow_r100': W.p23_mean_r100 - W.p20_mean_r100})
CT = CT.merge(NB, on='key', how='left'); CT.to_csv(os.path.join(H, 'ctx_features.csv'), index=False)
A = A0[A0.y.notna() | (A0.test == 'HILL')]
FL = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final.csv'))[['id', 'final', 'rf5']]
Hh = A[A.test == 'HILL'].drop(columns='y').merge(FL, on='id'); Hh = Hh[Hh.final != 'UNSURE'].copy(); Hh['y'] = Hh.final.isin(['NEW', 'CLEARED']).astype(int)
P = pd.concat([A[(A.test != 'HILL') & A.y.notna()].assign(hill=0), Hh.assign(hill=1)], ignore_index=True)
TSF = pd.read_csv(os.path.join(V4, 'ts', 'ts_features.csv')); P = P.merge(TSF, on='key', how='left').merge(CT, on='key', how='left')
y = P.y.values.astype(int); V = P.village.values; VS = sorted(set(V)); hm = (P.hill == 1).values
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']; TSALL = [c for c in TSF.columns if c.startswith('ts_')]
OB = ['ob_in', 'ob_r100', 'ob_r300', 'ob_n300', 'ob_grow300', 'ob_grow_r100']; NBF = ['nb_150', 'nb_300', 'nb_dr300', 'nb_dist']
FS = {'TS (12)': TSALL, 'TS + OB (18)': TSALL + OB, 'TS + OB + NB (22)': TSALL + OB + NBF, 'RF5 + OB (11)': F5 + OB, 'RF5 + OB + NB (15)': F5 + OB + NBF,
      'OB + NB only (10)': OB + NBF}
def run(fs, mn, seed=0):
    X = P[FS[fs]].values.astype(float); p = np.zeros(len(P))
    M = ExtraTreesClassifier if mn == 'ET' else RandomForestClassifier
    for v in VS:
        te = V == v; m = make_pipeline(SimpleImputer(strategy='median'), M(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=seed, n_jobs=1)).fit(X[~te], y[~te])
        p[te] = m.predict_proba(X[te])[:, 1]
    return fs, mn, p
out = Parallel(n_jobs=11)(delayed(run)(f, m) for f in FS for m in ('RF', 'ET'))
O = P[['key', 'id', 'village', 'hill', 'y', 'rf5', 'ndvi1']].copy()
for f, m, p in out: O[f'{f}|{m}'] = p
O['cur'] = (O.rf5 + O['TS (12)|ET']) / 2               # current best (RF5 + TS)
for f in FS:
    if f.startswith('TS +'): O[f'RF5 + {f}|ET avg'] = (O.rf5 + O[f'{f}|ET']) / 2
O.to_csv(os.path.join(H, 'ctx_oof.csv'), index=False)
def rec_at(p, yy, prec):
    pr, rc, th = precision_recall_curve(yy, p); ok = pr[:-1] >= prec
    return rc[:-1][ok].max() if ok.any() else 0
rng = np.random.default_rng(0); B = [rng.integers(0, hm.sum(), hm.sum()) for _ in range(1000)]
Oh = O[O.hill == 1].reset_index(drop=True); yh = Oh.y.values; band = pd.cut(Oh.ndvi1, [-1, .55, 1], labels=['open/light', 'green/dense']); rows = []
for c in [c for c in O.columns if '|' in c or c in ('rf5', 'cur')]:
    ph = Oh[c].values; d = [APS(yh[b], ph[b]) - APS(yh[b], Oh.cur.values[b]) for b in B]
    g = (band == 'green/dense').values
    rows.append(dict(score=c, H_AP=APS(yh, ph), AP_green=APS(yh[g], ph[g]), AP_open=APS(yh[~g], ph[~g]), R_P65=rec_at(ph, yh, .65), R_P70=rec_at(ph, yh, .70),
                     plains_AP=(lambda q: APS(q.y, q[c]) if q[c].notna().all() else np.nan)(O[O.hill == 0]), diff_vs_cur=np.mean(d), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
Rr = pd.DataFrame(rows).sort_values('H_AP', ascending=False); Rr.to_csv(os.path.join(H, 'ctx_eval.csv'), index=False)
pd.set_option('display.width', 250); print(Rr.round(3).to_string(index=False))
