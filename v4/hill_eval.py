"""Hilly blind test tables in the same format as Test 1-3.
- Rule 3 and deployed RF5 (trained on Test 1's 234 labels only, 500 trees x 5 seeds), as in Test 2 and 3
- RF5 features retrained on all 15 villages (680 labels)
- Recommended: Random Forest on the 21 features, 500 trees x 5 seeds, trained on all 15 villages
-> report/hill_eval.csv, report/hill_preds.csv (all 840 hilly candidates with scores and flag), report/hill_scored_sample.csv"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report'); os.makedirs(R, exist_ok=True)
A = pd.read_csv(os.path.join(H, 'all.csv'), low_memory=False)
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1',
       'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
T1 = A[(A.test == 'T1') & A.y.notna()]; L15 = A[(A.test != 'HILL') & A.y.notna()]; HC = A[A.test == 'HILL'].copy()
def rf(X, y, F, n=500, cls=RandomForestClassifier):
    return [make_pipeline(SimpleImputer(strategy='median'), cls(n, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1)).fit(X[F].values.astype(float), y) for s in range(5)]
def score(ms, F, X): return np.mean([m.predict_proba(X[F].values.astype(float))[:, 1] for m in ms], 0)
# deployed RF5 used fillna(0) in score_sample.py; keep that exactly
dep = [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(T1[F5].fillna(0).values, T1.y.astype(int).values) for s in range(5)]
HC['rf5_deployed'] = np.mean([m.predict_proba(HC[F5].fillna(0).values)[:, 1] for m in dep], 0)
HC['rf5_retrained'] = score(rf(L15, L15.y.astype(int).values, F5), F5, HC)
HC['rf21'] = score(rf(L15, L15.y.astype(int).values, F21), F21, HC)
HC['et21'] = score(rf(L15, L15.y.astype(int).values, F21, cls=ExtraTreesClassifier), F21, HC)
HC['r3'] = ((HC.base < .30) & (HC.drise >= .15) & (HC.feb >= .15) & (HC.jfm_n >= 2) & (HC.dtrees < 0) & (HC.px >= 4)).astype(int)
HC['flag'] = (HC.rf21 >= .5).astype(int)
HC[['id', 'village', 'lon', 'lat', 'px', 'rf5_deployed', 'rf5_retrained', 'rf21', 'et21', 'r3', 'flag', 'y']].round(3).to_csv(os.path.join(R, 'hill_preds.csv'), index=False)
S = HC[HC.y.notna()].copy(); y = S.y.astype(int).values
S.to_csv(os.path.join(R, 'hill_scored_sample.csv'), index=False)
rows = []
def add(name, f):
    tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
    rows.append(dict(Method=name, Flagged=tp + fp, TP=tp, FP=fp, FN=fn, TN=tn, Precision=tp / max(tp + fp, 1), Recall=tp / max(tp + fn, 1)))
add('Rule 3', S.r3.values == 1)
for col, nm in (('rf5_deployed', 'RF5 deployed (Test 1 labels)'), ('rf5_retrained', 'RF5 retrained (15 villages)'), ('rf21', 'RF-21 (recommended)'), ('et21', 'ExtraTrees-21')):
    for t in (.5, .6, .7): add(f'{nm} >= {t}', S[col].values >= t)
E = pd.DataFrame(rows); E.to_csv(os.path.join(R, 'hill_eval.csv'), index=False)
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
print('n', len(S), 'pos', y.sum(), 'candidates', len(HC), 'flagged rf21', HC.flag.sum())
for c in ('rf5_deployed', 'rf5_retrained', 'rf21', 'et21'): print(c, 'AP', round(AP(y, S[c]), 3), 'AUC', round(AUC(y, S[c]), 3))
print(E.round(3).to_string(index=False))
