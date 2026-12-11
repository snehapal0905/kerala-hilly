import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
from sklearn.inspection import permutation_importance
from compare import L, HL, y, yh, M, FS, metr, DW, S2, S1, CTX, DWX, TER, ESIM, EPC
# permutation importance: RF + logistic on the full pool (no raw emb), trained on 15 villages, scored on hill
POOL = DW + S2 + S1 + CTX + DWX + TER + ESIM + EPC
imp = []
for mn in ('Random Forest', 'Logistic L1', 'XGBoost'):
    m = M()[mn].fit(L[POOL].values.astype(float), y)
    for tag, X, yy in (('15 villages (in-sample)', L, y), ('hilly test', HL, yh)):
        r = permutation_importance(m, X[POOL].values.astype(float), yy, scoring='average_precision', n_repeats=20, random_state=0, n_jobs=4)
        for f, a, s in zip(POOL, r.importances_mean, r.importances_std): imp.append(dict(model=mn, on=tag, feature=f, imp=a, sd=s))
I = pd.DataFrame(imp); I.round(4).to_csv('an_importance.csv', index=False)
# forward selection (LOVO AP, logistic L1 and RF) from the full pool
from compare import VS
V = L.village.values
def lovo(mn, F):
    X = L[F].values.astype(float); p = np.zeros(len(L))
    for v in VS:
        tr, te = V != v, V == v; m = M()[mn]
        if mn == 'Random Forest': m.set_params(randomforestclassifier__n_estimators=150, randomforestclassifier__n_jobs=1)
        m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return AP(y, p)
from joblib import Parallel, delayed
fw = []
for mn in ('Logistic L1', 'Random Forest'):
    sel, best = [], 0
    for step in range(8):
        cand = [f for f in POOL if f not in sel]
        sc = Parallel(n_jobs=4)(delayed(lovo)(mn, sel + [f]) for f in cand)
        j = int(np.argmax(sc)); sel.append(cand[j]); fw.append(dict(model=mn, step=step + 1, added=cand[j], AP=sc[j])); print(mn, step + 1, cand[j], round(sc[j], 3), flush=True)
pd.DataFrame(fw).round(3).to_csv('an_forward.csv', index=False)
