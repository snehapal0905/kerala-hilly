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
