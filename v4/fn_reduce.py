"""Why is FN large and how far can it come down? Uses Claude's labels for all 840 hilly candidates (UNSURE dropped).
A) current RF-21, lower threshold.  B) RF-21 retrained with hilly labels added, leave-one-hilly-village-out (honest: the scored village is never in training).
-> report/fn_reduce.csv, report/fn_preds.csv"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.abspath(__file__))
A = pd.read_csv(os.path.join(H, 'all.csv'), low_memory=False)
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1',
       'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
L15 = A[(A.test != 'HILL') & A.y.notna()]; HC = A[A.test == 'HILL'].copy()
C = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
HC = HC.merge(C[['id', 'claude_label', 'rf21', 'rf5']], on='id')
HC['cy'] = HC.claude_label.map(lambda l: 1 if l in ('NEW', 'CLEARED') else np.nan if l == 'UNSURE' else 0)
def fit(X, y, cls=RandomForestClassifier, w='balanced'):
    return [make_pipeline(SimpleImputer(strategy='median'), cls(500, min_samples_leaf=3, max_features='sqrt', class_weight=w, random_state=s, n_jobs=-1)).fit(X[F21].values.astype(float), y) for s in range(5)]
def sc(ms, X): return np.mean([m.predict_proba(X[F21].values.astype(float))[:, 1] for m in ms], 0)
HL = HC[HC.cy.notna()]
for name, cls in (('loo_rf', RandomForestClassifier), ('loo_et', ExtraTreesClassifier)):
    HC[name] = np.nan
    for v in HC.village.unique():
        tr = pd.concat([L15[F21 + ['y']], HL[HL.village != v][F21].assign(y=HL[HL.village != v].cy)])
        HC.loc[HC.village == v, name] = sc(fit(tr, tr.y.astype(int).values, cls), HC[HC.village == v])
HC[['id', 'village', 'rf21', 'rf5', 'loo_rf', 'loo_et', 'claude_label', 'cy']].round(3).to_csv(os.path.join(H, 'report/fn_preds.csv'), index=False)
S = HC[HC.cy.notna()]; y = S.cy.values.astype(int); rows = []
for col, nm in (('rf5', 'RF5 (current)'), ('rf21', 'RF-21 (current)'), ('loo_rf', 'RF-21 + hilly labels'), ('loo_et', 'ExtraTrees-21 + hilly labels')):
    for t in (.3, .35, .4, .45, .5, .6, .7):
        f = S[col].values >= t; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
        rows.append(dict(Model=nm, Thr=t, Flagged=tp + fp, TP=tp, FP=fp, FN=fn, TN=tn, Precision=round(tp / max(tp + fp, 1), 2), Recall=round(tp / (tp + fn), 2)))
E = pd.DataFrame(rows); E.to_csv(os.path.join(H, 'report/fn_reduce.csv'), index=False); print(E.to_string(index=False))
from sklearn.metrics import average_precision_score as AP
for c in ('rf5', 'rf21', 'loo_rf', 'loo_et'): print(c, 'AP', round(AP(y, S[c]), 3))
# per village FN at 0.5 / 0.4
for v in S.village.unique():
    s = S[S.village == v]; print(v, 'real', int(s.cy.sum()), *[f'{c}@{t}: FN {int(((s[c] < t) & (s.cy == 1)).sum())} FP {int(((s[c] >= t) & (s.cy == 0)).sum())}' for c in ('rf21', 'loo_rf') for t in (.5, .4)])
