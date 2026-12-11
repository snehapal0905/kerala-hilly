"""Numbers for the simple report.
A) every flagged hilly patch (RF-21 or RF5 >= 0.5) with verdict -> report/all_flags.csv
B) same-training head-to-head: RF5 vs RF-21, both trained on Test 1 labels only, scored on the random samples of Test 2, Test 3, Hilly -> report/h2h.csv"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
P = pd.read_csv('report/hill_preds.csv'); L = pd.read_csv('hill/outputs/labels.csv')[['id', 'label', 'in_random']]
X = pd.read_csv('report/flag_extra.csv'); lab = dict(l.split() for l in open('report/flag_labels.txt') if l.strip())
X['label'] = [lab[str(i)] for i in range(len(X))]
F = P[(P.rf21 >= .5) | (P.rf5_deployed >= .5)].merge(pd.concat([L[['id', 'label']], X[['id', 'label']]]), on='id', how='left')
F['verdict'] = np.where(F.label.isin(['NEW', 'CLEARED']), 'REAL', np.where(F.label == 'UNSURE', 'UNSURE', 'NOT REAL'))
F.to_csv('report/all_flags.csv', index=False)
for c, n in (('rf21', 'RF-21'), ('rf5_deployed', 'RF5')):
    f = F[F[c] >= .5]; k = f[f.verdict != 'UNSURE']
    print(n, 'flags', len(f), 'unsure', (f.verdict == 'UNSURE').sum(), 'real', (k.verdict == 'REAL').sum(), 'not', (k.verdict == 'NOT REAL').sum(), 'precision', round((k.verdict == 'REAL').mean(), 3))
print(F.groupby('village').apply(lambda g: pd.Series({'rf21': (g.rf21 >= .5).sum(), 'rf21_real': ((g.rf21 >= .5) & (g.verdict == 'REAL')).sum(), 'rf5': (g.rf5_deployed >= .5).sum(), 'rf5_real': ((g.rf5_deployed >= .5) & (g.verdict == 'REAL')).sum()})))
# B
A = pd.read_csv('all.csv', low_memory=False)
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
T1 = A[(A.test == 'T1') & A.y.notna()]; y1 = T1.y.astype(int).values
m5 = [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(T1[F5].fillna(0).values, y1) for s in range(5)]
m21 = [make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1)).fit(T1[F21].values.astype(float), y1) for s in range(5)]
rows = []
names = {'T2': 'Test 2 (Pattannur, Perumpadappa, Thalayazham, Vellanad, Parudur)', 'T3': 'Test 3 (Malapattam, Veliyankode, Karumathra, Ezhikkara, Chempu)', 'HILL': 'Hilly (Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode)'}
for t in ('T2', 'T3', 'HILL'):
    D = A[(A.test == t) & A.y.notna() & (A.in_random == 1)]; y = D.y.astype(int).values
    p5 = np.mean([m.predict_proba(D[F5].fillna(0).values)[:, 1] for m in m5], 0); p21 = np.mean([m.predict_proba(D[F21].values.astype(float))[:, 1] for m in m21], 0)
    for n, p in (('RF5 (5 features)', p5), ('RF-21 (21 features)', p21)):
        for th in (.5, .7):
            f = p >= th; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
            rows.append(dict(test=names[t], model=n, threshold=th, counted=len(y), real=int(y.sum()), flagged=tp + fp, TP=tp, FP=fp, FN=int(y.sum()) - tp, TN=int((~f & (y == 0)).sum()),
                             precision=tp / max(tp + fp, 1), recall=tp / y.sum()))
R = pd.DataFrame(rows); R.round(3).to_csv('report/h2h.csv', index=False); print(R.round(2).to_string(index=False))
