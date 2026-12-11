"""Freeze the ensemble model trained on ALL 1,905 labels -> wayanad_final/final_model_v2/
score = mean( sqrt(RF5 x TS-ET), ET-33 ), flag at >= 0.41
RF5   : unchanged (Test 1, 5 features)
TS-ET : ExtraTrees on 12 monthly time-series features
ET-33 : ExtraTrees on 21 patch features + 12 time-series features"""
import warnings; warnings.filterwarnings('ignore')
import os, json, shutil, joblib, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
V4 = 'C:/Users/Sneha/Downloads/wayanad_final/v4/'; OUT = 'C:/Users/Sneha/Downloads/wayanad_final/final_model_v2/'; os.makedirs(OUT, exist_ok=True)
D = pd.read_csv(V4 + 'p70/oof2.csv')
F21 = ['px', 'base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'old_in', 'old_near', 'slope']
TSF = json.load(open('C:/Users/Sneha/Downloads/wayanad_final/final_model_geo/config.json'))['ts_features']
med = D[TSF].median()
et = lambda: ExtraTreesClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=-1)
ts = et().fit(D[TSF].fillna(med).values, D.y.values)
e33 = et().fit(np.c_[D[F21].fillna(0).values, D[TSF].fillna(med).values], D.y.values)
joblib.dump(dict(ts=ts, e33=e33, med=med.to_dict(), F21=F21, TSF=TSF, F5=['d_bright', 'feb', 'base', 'old_in', 'd_vv'], thr=0.41), OUT + 'models.joblib')
shutil.copy('C:/Users/Sneha/Downloads/wayanad_final/final_model_geo/rf5.joblib', OUT + 'rf5.joblib')
imp = pd.Series(e33.feature_importances_, F21 + TSF).sort_values(ascending=False).round(3)
imp.to_csv(OUT + 'importance_et33.csv'); pd.Series(ts.feature_importances_, TSF).sort_values(ascending=False).round(3).to_csv(OUT + 'importance_ts.csv')
json.dump(dict(name='Ensemble v2', date='2026-12-10', formula='score = ( sqrt(RF5 * TS) + ET33 ) / 2', threshold=0.41, labels=len(D), real=int(D.y.sum())), open(OUT + 'config.json', 'w'), indent=2)
print('saved', OUT); print(imp.to_string())
