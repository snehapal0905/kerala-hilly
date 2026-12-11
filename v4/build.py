"""Combine candidates + extra features + labels of all sets -> all.csv. Derived features added here."""
import warnings; warnings.filterwarnings("ignore")
import os, numpy as np, pandas as pd
from sklearn.decomposition import PCA
SETS = {'v3': '../v3/outputs', 'v3b': '../v3b/outputs', 'v3c': '../v3c/outputs', 'hill': 'hill/outputs'}
T = {'v3': 'T1', 'v3b': 'T2', 'v3c': 'T3', 'hill': 'HILL'}
P = []
for s, o in SETS.items():
    if not os.path.exists(f'extra_{s}.csv'): continue
    C = pd.read_csv(f'{o}/cands.csv').merge(pd.read_csv(f'extra_{s}.csv').rename(columns={'mean': 'esim', 'min': 'esim_min', 'p10': 'esim_p10'}), on='id')
    lf = f'{o}/labels.csv' if s != 'hill' else 'hill/outputs/labels.csv'
    if os.path.exists(lf):
        L = pd.read_csv(lf)[['id', 'label', 'in_random']]; C = C.merge(L, on='id', how='left')
    else: C['label'] = np.nan; C['in_random'] = np.nan
    C['set'] = s; C['test'] = T[s]; C['uid'] = s + ':' + C.id; P.append(C)
A = pd.concat(P, ignore_index=True)
# derived
for c in ('bare', 'built', 'crops', 'grass', 'shrub', 'trees', 'water'): A[f'dd_{c}'] = A[f'p1_{c}'] - A[f'p0_{c}']
A['d_tex'] = A.p1_tex - A.p0_tex; A['tex1'] = A.p1_tex; A['lpx'] = np.log(A.px); A['d_ratio'] = A.d_vh - A.d_vv
A['esim_d'] = A.esim - A.groupby('village').esim.transform('median')  # village-relative embedding change
e4 = A[[f'e4_{i:02d}' for i in range(64)]].values; e5 = A[[f'e5_{i:02d}' for i in range(64)]].values
d = e5 - e4; pc = PCA(8, random_state=0).fit(d)  # unsupervised, fit on all candidates (no labels)
for i, v in enumerate(pc.transform(d).T): A[f'epc{i}'] = v
for i in range(64): A[f'ed_{i:02d}'] = d[:, i]
A['y'] = np.where(A.label.isna() | (A.label == 'UNSURE'), np.nan, A.label.isin(['NEW', 'CLEARED']).astype(float))
A.to_csv('all.csv', index=False)
print(A.groupby('test').agg(cands=('id', 'size'), labelled=('y', 'count'), pos=('y', 'sum'), slope=('slope30', 'mean')).round(2))
print('PCA var', pc.explained_variance_ratio_.round(3))
