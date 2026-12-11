"""Score forward-selected feature sets (an_forward.csv) on the hilly blind test. -> an_forward_hill.csv"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
from compare import L, HL, y, yh, M
FW = pd.read_csv('an_forward.csv'); rows = []
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
for mn in ('Logistic L1', 'Random Forest'):
    D = FW[FW.model == mn]
    for k in (3, 5, 8):
        F = list(D.added[:k])
        ps = [M()[mn].set_params(**({'randomforestclassifier__random_state': s} if mn == 'Random Forest' else {})).fit(L[F].values.astype(float), y).predict_proba(HL[F].values.astype(float))[:, 1] for s in range(5 if mn == 'Random Forest' else 1)]
        p = np.mean(ps, 0); f = p >= .5
        rows.append(dict(model=mn, features=f'forward top {k}: ' + ', '.join(F), lovo_AP=D.AP.iloc[k - 1], hilly_AP=AP(yh, p), flagged=int(f.sum()), TP=int((f & (yh == 1)).sum()), precision=(yh[f].mean() if f.any() else np.nan)))
R = pd.DataFrame(rows).round(3); R.to_csv('an_forward_hill.csv', index=False); print(R.to_string(index=False))
