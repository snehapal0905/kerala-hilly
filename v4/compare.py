"""Model x feature-set comparison, leave-one-village-out over the 15 labelled villages. -> res_grid.csv, oof_grid.parquet"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
A = pd.read_csv('all.csv', low_memory=False); L = A[A.y.notna() & (A.test != 'HILL')].reset_index(drop=True); y = L.y.values.astype(int)
HL = A[A.y.notna() & (A.test == 'HILL')].reset_index(drop=True); yh = HL.y.values.astype(int)
DW = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx']
S2 = ['d_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1']
S1 = ['d_vv', 'd_vh', 'vv1', 'd_ratio']
CTX = ['old_in', 'old_near', 'slope']
DWX = ['dd_bare', 'dd_built', 'dd_crops', 'dd_grass', 'dd_shrub', 'dd_trees', 'dd_water', 'p1_bare']
TER = ['elev', 'slope30', 'd_tex', 'tex1']
ESIM = ['esim', 'esim_min', 'esim_p10', 'esim_d']
EPC = [f'epc{i}' for i in range(8)]
ERAW = [f'ed_{i:02d}' for i in range(64)] + [f'e5_{i:02d}' for i in range(64)]
FS = {'RF5 (current 5)': ['d_bright', 'feb', 'base', 'old_in', 'd_vv'],
      'DW only': DW, 'DW+S2': DW + S2, 'DW+S2+S1': DW + S2 + S1, 'Old all 21': DW + S2 + S1 + CTX,
      'Old + DW classes': DW + S2 + S1 + CTX + DWX, 'Old + DW cls + terrain/texture': DW + S2 + S1 + CTX + DWX + TER,
      'Embedding sim only': ESIM, 'Embedding sim + PCA': ESIM + EPC, 'RF5 + embedding sim': ['d_bright', 'feb', 'base', 'old_in', 'd_vv'] + ESIM,
      'Everything (no raw emb)': DW + S2 + S1 + CTX + DWX + TER + ESIM + EPC, 'Embedding raw 128 + sim': ESIM + ERAW}
def M():
    sc = lambda m: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), m)
    im = lambda m: make_pipeline(SimpleImputer(strategy='median'), m)
    return {'Logistic L1': sc(LogisticRegression(penalty='l1', C=0.5, solver='liblinear', class_weight='balanced')),
            'Logistic L2': sc(LogisticRegression(C=0.5, class_weight='balanced', max_iter=2000)),
            'LDA': sc(LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
            'Naive Bayes': sc(GaussianNB()),
            'kNN (k=15)': sc(KNeighborsClassifier(15, weights='distance')),
            'SVM RBF': sc(SVC(C=1, gamma='scale', class_weight='balanced', probability=True, random_state=0)),
            'MLP (32-16)': sc(MLPClassifier((32, 16), alpha=1e-2, max_iter=2000, early_stopping=True, random_state=0)),
            'Random Forest': im(RandomForestClassifier(400, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=1)),
            'Extra Trees': im(ExtraTreesClassifier(400, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=1)),
            'HistGradBoost': HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced', random_state=0),
            'XGBoost': XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=3, n_jobs=1, verbosity=0, random_state=0),
            'LightGBM': LGBMClassifier(n_estimators=300, num_leaves=8, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight='balanced', verbose=-1, n_jobs=1, random_state=0),
            'CatBoost': CatBoostClassifier(iterations=400, depth=4, learning_rate=0.05, auto_class_weights='Balanced', verbose=0, random_seed=0, thread_count=1),
            'Stack (LR+RF+XGB)': StackingClassifier([('lr', sc(LogisticRegression(C=0.5, class_weight='balanced', max_iter=2000))),
                                                     ('rf', im(RandomForestClassifier(300, min_samples_leaf=3, class_weight='balanced', random_state=0, n_jobs=1))),
                                                     ('xgb', XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, scale_pos_weight=3, n_jobs=1, verbosity=0))],
                                                    final_estimator=LogisticRegression(class_weight='balanced'), cv=5, stack_method='predict_proba')}
V = L.village.values; VS = sorted(set(V))
def run(fs, mn):
    X = L[FS[fs]].values.astype(float); p = np.zeros(len(L))
    for v in VS:
        tr, te = V != v, V == v
        m = M()[mn]; m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    m = M()[mn]; m.fit(X, y); ph = m.predict_proba(HL[FS[fs]].values.astype(float))[:, 1]
    return fs, mn, p, ph
def metr(p, yy):
    pr, rc, th = precision_recall_curve(yy, p); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    k = max(1, int(round(.10 * len(yy)))); top = np.argsort(-p)[:k]
    f5, f7 = p >= .5, p >= .7
    return dict(AP=average_precision_score(yy, p), AUC=roc_auc_score(yy, p), bestF1=f1.max(),
                P_top10pct=yy[top].mean(), P_at_R30=pr[rc >= .30].max(),
                P05=yy[f5].mean() if f5.any() else np.nan, R05=(f5 & (yy == 1)).sum() / yy.sum(), N05=int(f5.sum()),
                P07=yy[f7].mean() if f7.any() else np.nan, R07=(f7 & (yy == 1)).sum() / yy.sum(), N07=int(f7.sum()))
if __name__ == '__main__':
    jobs = [(f, m) for f in FS for m in M() if not (f == 'Embedding raw 128 + sim' and m in ('Naive Bayes',))]
    out = Parallel(n_jobs=-1, verbose=2)(delayed(run)(f, m) for f, m in jobs)
    rows, O = [], {}
    rnd = (L.in_random == 1).values
    OH = {}
    for f, m, p, ph in out:
        O[f'{f}|{m}'] = p; OH[f'{f}|{m}'] = ph
        r = dict(features=f, model=m, nfeat=len(FS[f]), **metr(p, y)); r['AP_random'] = average_precision_score(y[rnd], p[rnd])
        r.update({'H_' + k: v for k, v in metr(ph, yh).items()}); rows.append(r)
    pd.DataFrame(OH).assign(uid=HL.uid, village=HL.village, y=yh).to_parquet('hill_grid.parquet')
    R = pd.DataFrame(rows).round(3).sort_values('AP', ascending=False); R.to_csv('res_grid.csv', index=False)
    pd.DataFrame(O).assign(uid=L.uid, village=L.village, test=L.test, y=y).to_parquet('oof_grid.parquet')
    print(R.head(25).to_string(index=False)); print('base rate', y.mean().round(3), 'n', len(y))
