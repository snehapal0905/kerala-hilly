"""Score new villages with v3-RF5 trained on the first 5 villages' 234 labels (no retraining on new data). Sample = 200 random + all score>=0.5 not in random."""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
L = pd.read_csv(os.path.join(H, '..', 'v3', 'outputs', 'labels.csv')); L = L[L.label != 'UNSURE']; y = L.label.isin(['NEW', 'CLEARED']).astype(int).values
F = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
M = [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(L[F].fillna(0).values, y) for s in range(5)]
C = pd.read_csv(os.path.join(O, 'cands.csv')); C['rf5'] = np.mean([m.predict_proba(C[F].fillna(0).values)[:, 1] for m in M], 0).round(3)
C['r3'] = ((C.base < .30) & (C.drise >= .15) & (C.feb >= .15) & (C.jfm_n >= 2) & (C.dtrees < 0) & (C.px >= 4)).astype(int)
C.to_csv(os.path.join(O, 'scores.csv'), index=False)
rnd = C.sample(200, random_state=11)
S = pd.concat([rnd.assign(in_random=1), C[((C.rf5 >= .5) | (C.r3 == 1)) & ~C.id.isin(rnd.id)].assign(in_random=0)]).reset_index(drop=True)
S.to_csv(os.path.join(O, 'sample.csv'), index=False)
print(C.groupby('village').rf5.apply(lambda s: pd.Series({'cands': len(s), '>=0.5': (s >= .5).sum(), '>=0.7': (s >= .7).sum()})).unstack())
print('R3', C.r3.sum(), 'sample', len(S), 'extra', (S.in_random == 0).sum())
