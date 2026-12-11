"""Score every Thrissur-5 candidate with Simple-5 (logistic, 5 features), RF-21 and deployed RF5.
Training exactly as before: Simple-5 and RF-21 on the 15 labelled villages, RF5 on Test 1. None of the Thrissur-5 villages is used in training.
-> outputs/scores.csv, outputs/simple5_formula.txt"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
A = pd.read_csv(os.path.join(H, '..', 'all.csv'), low_memory=False)
T1 = A[(A.test == 'T1') & A.y.notna()]; L15 = A[(A.test != 'HILL') & A.y.notna()]
C = pd.read_csv(os.path.join(O, 'cands.csv')); C['lpx'] = np.log(C.px); C['d_ratio'] = C.d_vh - C.d_vv
S5 = ['d_bright', 'bsi1', 'ndvi1', 'drise', 'base']
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
F21 = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1',
       'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
y15 = L15.y.astype(int).values
lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000)).fit(L15[S5].values.astype(float), y15)
C['s5'] = lr.predict_proba(C[S5].values.astype(float))[:, 1]
sc, m = lr[1], lr[2]; co = m.coef_[0] / sc.scale_; b = m.intercept_[0] - (m.coef_[0] * sc.mean_ / sc.scale_).sum()
med = dict(zip(S5, lr[0].statistics_))
txt = ('Simple-5 score = 1 / (1 + exp(-z))\nz = %.4f ' % b + ' '.join(f'{c:+.4f}*{f}' for c, f in zip(co, S5)) +
       '\nFlag when score >= 0.7 (strict) or >= 0.5 (catch more).\nMissing value -> training median: ' + ', '.join(f'{k}={v:.4f}' for k, v in med.items()))
open(os.path.join(O, 'simple5_formula.txt'), 'w').write(txt + '\n'); print(txt)
rf21 = [make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1)).fit(L15[F21].values.astype(float), y15) for s in range(5)]
C['rf21'] = np.mean([q.predict_proba(C[F21].values.astype(float))[:, 1] for q in rf21], 0)
dep = [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(T1[F5].fillna(0).values, T1.y.astype(int).values) for s in range(5)]
C['rf5'] = np.mean([q.predict_proba(C[F5].fillna(0).values)[:, 1] for q in dep], 0)
C.round(4).to_csv(os.path.join(O, 'scores.csv'), index=False)
print(len(C), 'candidates'); print(C.groupby('village').agg(n=('id', 'size'), s5_07=('s5', lambda s: (s >= .7).sum()), s5_05=('s5', lambda s: (s >= .5).sum()),
      rf21_05=('rf21', lambda s: (s >= .5).sum()), rf5_05=('rf5', lambda s: (s >= .5).sum())))
