"""(1) Why FN is large on hilly. (2) Small, scalable models vs RF-21.
Train on 15 labelled villages, test on all 840 hilly (Claude labels, UNSURE dropped). -> report/simple_scale.csv"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score as AP
H = os.path.dirname(os.path.abspath(__file__))
A = pd.read_csv(os.path.join(H, 'all.csv'), low_memory=False)
L15 = A[(A.test != 'HILL') & A.y.notna()]
HC = A[A.test == 'HILL'].copy()
C = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
HC = HC.merge(C[['id', 'claude_label', 'rf21', 'rf5']], on='id')
HC['cy'] = HC.claude_label.map(lambda l: 1 if l in ('NEW', 'CLEARED') else np.nan if l == 'UNSURE' else 0)
S = HC[HC.cy.notna()].copy(); y = S.cy.values.astype(int)

print('=== WHY FN ===')
S['grp'] = np.where(y == 0, 'not real', np.where(S.rf21 >= .5, 'TP', 'FN'))
cols = ['px', 'rf21', 'd_bright', 'ndvi1', 'bsi1', 'drise', 'base', 'slope', 'dtrees']
print(S.groupby('grp')[cols].median().round(3).to_string())
fn = S[S.grp == 'FN']
print('FN by village:', fn.village.value_counts().to_dict(), ' FN total', len(fn))
print('FN rf21 bins:', pd.cut(fn.rf21, [0, .2, .3, .4, .5]).value_counts().sort_index().to_dict())
print('FN label:', fn.claude_label.value_counts().to_dict())
print('FN px <=5:', int((fn.px <= 5).sum()), ' ndvi1>0.6:', int((fn.ndvi1 > .6).sum()))

SETS = {
    'S2-only 3 (d_bright, bsi1, ndvi1)': ['d_bright', 'bsi1', 'ndvi1'],
    'S2-only 4 (+d_ndvi)': ['d_bright', 'bsi1', 'ndvi1', 'd_ndvi'],
    'S2+DW 5 (+drise, base)': ['d_bright', 'bsi1', 'ndvi1', 'drise', 'base'],
    'S2+DW+S1 6 (+d_vv)': ['d_bright', 'bsi1', 'ndvi1', 'drise', 'base', 'd_vv'],
    'RF5 features': ['feb', 'd_bright', 'd_vv', 'base', 'old_in'],
}
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1',
       'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
def rf(F): return [make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(300, min_samples_leaf=5, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1)).fit(L15[F].values.astype(float), L15.y.astype(int)) for s in range(3)]
def lr(F): return [make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000)).fit(L15[F].values.astype(float), L15.y.astype(int))]
rows = []
def ev(name, p):
    for t in (.5, .6, .7):
        f = p >= t; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn_ = int((~f & (y == 1)).sum())
        rows.append(dict(Model=name, Thr=t, Flagged=tp + fp, TP=tp, FP=fp, FN=fn_, Precision=round(tp / max(tp + fp, 1), 2), Recall=round(tp / (tp + fn_), 2), AP=round(AP(y, p), 3)))
ev('RF-21 (reference)', S.rf21.values); ev('RF5 (reference)', S.rf5.values)
for nm, F in SETS.items():
    ev('RF ' + nm, np.mean([m.predict_proba(S[F].values.astype(float))[:, 1] for m in rf(F)], 0))
    m = lr(F)[0]; ev('Logistic ' + nm, m.predict_proba(S[F].values.astype(float))[:, 1])
    if nm.startswith('S2-only 3'):
        sc = m[1]; co = m[2].coef_[0] / sc.scale_; b = m[2].intercept_[0] - (m[2].coef_[0] * sc.mean_ / sc.scale_).sum()
        print('LOGISTIC 3 equation: z =', round(b, 3), ' '.join(f'{c:+.3f}*{f}' for c, f in zip(co, F)))
E = pd.DataFrame(rows); E.to_csv(os.path.join(H, 'report/simple_scale.csv'), index=False)
print(E.to_string(index=False))
