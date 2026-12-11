"""Do monthly time-series features help? Same fair test as bench2: leave-one-village-out over 19 villages (680 + 839 labels).
Small TS set chosen BEFORE seeing results: ts_ndvi_drop2, ts_bsi_jump, ts_vh_jump (greenery fall, bare-soil jump, radar jump).
-> report/ts_eval.csv, ts_oof.csv, ts_village_0.35.csv"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as APS, precision_recall_curve
H = os.path.dirname(os.path.abspath(__file__)); V4 = os.path.dirname(H); sys.path.insert(0, V4)
A = pd.read_csv(os.path.join(V4, 'all.csv'), low_memory=False); A['key'] = A.test + ':' + A.id
FL = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final.csv'))[['id', 'final', 'rf5']]
Hh = A[A.test == 'HILL'].drop(columns='y').merge(FL, on='id'); Hh = Hh[Hh.final != 'UNSURE'].copy(); Hh['y'] = Hh.final.isin(['NEW', 'CLEARED']).astype(int)
P = pd.concat([A[(A.test != 'HILL') & A.y.notna()].assign(hill=0), Hh.assign(hill=1)], ignore_index=True)
TSF = pd.read_csv(os.path.join(H, 'ts_features.csv')); P = P.merge(TSF, on='key', how='left')
y = P.y.values.astype(int); V = P.village.values; VS = sorted(set(V)); hm = (P.hill == 1).values
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']; TS3 = ['ts_ndvi_drop2', 'ts_bsi_jump', 'ts_vh_jump']
TSALL = [c for c in TSF.columns if c.startswith('ts_')]
DWS2 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1']
FS = {'RF5 (5)': F5, 'RF5 + TS3 (8)': F5 + TS3, 'RF5 + all TS (17)': F5 + TSALL, 'TS only (12)': TSALL, 'DW+S2 (14)': DWS2, 'DW+S2 + TS3 (17)': DWS2 + TS3}
def MOD(n):
    im = lambda m: make_pipeline(SimpleImputer(strategy='median'), m)
    return {'RF': im(RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=1)),
            'ExtraTrees': im(ExtraTreesClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=1)),
            'Logistic': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.5, class_weight='balanced', max_iter=3000))}[n]
def run(fs, mn):
    X = P[FS[fs]].values.astype(float); p = np.zeros(len(P))
    for v in VS:
        te = V == v; m = MOD(mn).fit(X[~te], y[~te]); p[te] = m.predict_proba(X[te])[:, 1]
    return fs, mn, p
def rec_at(p, yy, prec):
    pr, rc, th = precision_recall_curve(yy, p); ok = pr[:-1] >= prec
    return rc[:-1][ok].max() if ok.any() else 0
out = Parallel(n_jobs=11)(delayed(run)(f, m) for f in FS for m in ('RF', 'ExtraTrees', 'Logistic'))
rng = np.random.default_rng(0); B = [rng.integers(0, hm.sum(), hm.sum()) for _ in range(1000)]
yh = y[hm]; base = P.rf5.values[hm]; rows = []; O = P[['key', 'village', 'hill', 'y', 'rf5']].copy()
for f, m, p in out:
    O[f'{f}|{m}'] = p; ph = p[hm]; d = [APS(yh[b], ph[b]) - APS(yh[b], base[b]) for b in B]
    rows.append(dict(features=f, model=m, H_AP=APS(yh, ph), H_R_P70=rec_at(ph, yh, .7), H_R_P60=rec_at(ph, yh, .6), plains_AP=APS(y[~hm], p[~hm]),
                     AP_diff_vs_deployed=np.mean(d), CI_lo=np.percentile(d, 2.5), CI_hi=np.percentile(d, 97.5),
                     **{'AP_' + v[:4]: APS(y[V == v], p[V == v]) for v in ('Maranalloor', 'Puthoor', 'Pilakkad', 'Velloor', 'Thirumittacode')}))
d = [APS(yh[b], base[b]) for b in B]
rows.append(dict(features='RF5 deployed (Test 1 only)', model='RF', H_AP=APS(yh, base), H_R_P70=rec_at(base, yh, .7), H_R_P60=rec_at(base, yh, .6)))
R = pd.DataFrame(rows).sort_values('H_AP', ascending=False); R.to_csv(os.path.join(V4, 'report', 'ts_eval.csv'), index=False); O.to_csv(os.path.join(H, 'ts_oof.csv'), index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))
