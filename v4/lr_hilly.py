"""Logistic regression with automatic feature selection (L1 / lasso) on the 5 hilly villages.
Pool: the 21 satellite features. Features are standardised, so weights are comparable. L1 sets useless features to exactly 0.
Strength C chosen by leave-one-village-out CV inside the training villages only.
Test: leave-one-hilly-village-out (train = 15 villages + other 4 hilly villages, Claude labels), same as RF5 new.
-> report/lr_hilly.csv, report/lr_hilly_preds.csv, report/lr_weights.csv"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score as AP
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report')
A = pd.read_csv(os.path.join(H, 'all.csv'), low_memory=False)
CL = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
HC = A[A.test == 'HILL'].drop(columns='y').merge(CL[['id', 'village', 'claude_label']].rename(columns={'village': 'vname'}), on='id')
HC['y'] = HC.claude_label.map(lambda l: 1 if l in ('NEW', 'CLEARED') else np.nan if l == 'UNSURE' else 0)
L15 = A[(A.test != 'HILL') & A.y.notna()].copy(); L15['vname'] = L15.id.str[:3]
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1',
       'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
CS = [0.002, 0.003, 0.005, 0.0075, 0.01, 0.02, 0.03, 0.1, 0.3, 1.0]
def model(F, C, l1=True):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(penalty='l1' if l1 else 'l2', C=C, solver='liblinear', class_weight='balanced', max_iter=5000))
def pick_C(tr, F, tol=0.0):  # inner leave-one-village-out on training villages; tol>0 = strongest C within tol of best AP (fewer features)
    res = {}
    for C in CS:
        p = np.zeros(len(tr))
        for g in tr.vname.unique():
            m = (tr.vname == g).values
            if tr.y[m].nunique() < 2 and m.sum() < 5: continue
            p[m] = model(F, C).fit(tr[~m][F].values.astype(float), tr.y[~m].astype(int)).predict_proba(tr[m][F].values.astype(float))[:, 1]
        res[C] = AP(tr.y.astype(int), p)
    best = max(res.values())
    return min(C for C, a in res.items() if a >= best - tol)
HL = HC[HC.y.notna()]
for col, F, sel, tol in (('lr_small', F21, True, 0.01), ('lr_l1', F21, True, 0.0), ('lr_f5', F5, False, 0)):
    HC[col] = np.nan
    for v in HC.vname.unique():
        tr = pd.concat([L15[F + ['y', 'vname']], HL[HL.vname != v][F + ['y', 'vname']]], ignore_index=True)
        C = pick_C(tr, F, tol) if sel else 1.0
        m = model(F, C, l1=sel).fit(tr[F].values.astype(float), tr.y.astype(int))
        HC.loc[HC.vname == v, col] = m.predict_proba(HC[HC.vname == v][F].values.astype(float))[:, 1]
        print(col, v, 'C', C, 'features kept', int((m[-1].coef_[0] != 0).sum()), flush=True)
# final weights shown to the user: trained on all 20 villages
allv = pd.concat([L15[F21 + ['y', 'vname']], HL[F21 + ['y', 'vname']]], ignore_index=True)
C = pick_C(allv, F21, 0.01); m = model(F21, C).fit(allv[F21].values.astype(float), allv.y.astype(int))
sc, co = m[1], m[2].coef_[0]
W = pd.DataFrame(dict(feature=F21, weight_std=co, weight_raw=co / sc.scale_, mean=sc.mean_, sd=sc.scale_)).sort_values('weight_std', key=abs, ascending=False)
W['kept'] = W.weight_std != 0; W.to_csv(os.path.join(R, 'lr_weights.csv'), index=False)
icpt = m[2].intercept_[0] - (co * sc.mean_ / sc.scale_).sum()
open(os.path.join(R, 'lr_formula.txt'), 'w').write(f'C={C}\nz = {icpt:.4f} ' + ' '.join(f'{w:+.4f}*{f}' for f, w in zip(W.feature, W.weight_raw) if w != 0) + '\nscore = 1/(1+exp(-z))\n')
print(W.round(4).to_string(index=False)); print(open(os.path.join(R, 'lr_formula.txt')).read())
P = pd.read_csv(os.path.join(R, 'rf5_hilly_preds.csv'))[['id', 'rf5', 'rf5_new']]
HC = HC.merge(P, on='id'); S = HC[HC.y.notna()]; rows = []
NAMES = (('lr_small', 'Logistic SIMPLE (few features, L1)'), ('lr_l1', 'Logistic (all useful features, L1)'), ('lr_f5', 'Logistic (RF5\'s 5 features)'), ('rf5_new', 'RF5 new (retrained)'), ('rf5', 'RF5 now'))
for col, nm in NAMES:
    for vv in ['All 5 villages'] + sorted(S.vname.unique()):
        s = S if vv == 'All 5 villages' else S[S.vname == vv]; y = s.y.values.astype(int)
        for t in (.5, .7):
            f = s[col].values >= t; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
            rows.append(dict(Model=nm, Village=vv, Thr=t, TP=tp, FP=fp, FN=fn, TN=tn, Precision=round(tp / max(tp + fp, 1), 2), Recall=round(tp / max(tp + fn, 1), 2), AP=round(AP(y, s[col]), 3) if y.sum() else None))
E = pd.DataFrame(rows); E.to_csv(os.path.join(R, 'lr_hilly.csv'), index=False)
pd.set_option('display.width', 220); print(E[E.Village == 'All 5 villages'].to_string(index=False))
HC[['id', 'vname', 'lr_small', 'lr_l1', 'lr_f5', 'rf5_new', 'rf5', 'claude_label']].rename(columns={'vname': 'village'}).round(3).to_csv(os.path.join(R, 'lr_hilly_preds.csv'), index=False)
