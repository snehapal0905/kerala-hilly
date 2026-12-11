"""Score a village folder with the frozen ensemble v2. usage: python score_new.py <folder>
Needs <folder>/outputs/cands.csv and ts_features.csv (from final_model_geo/ts_for_new.py). -> <folder>/outputs/scores_v2.csv"""
import warnings; warnings.filterwarnings('ignore')
import os, sys, joblib, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); M = joblib.load(os.path.join(H, 'models.joblib')); rf5 = joblib.load(os.path.join(H, 'rf5.joblib'))
O = os.path.join(sys.argv[1], 'outputs')
C = pd.read_csv(os.path.join(O, 'cands.csv')).merge(pd.read_csv(os.path.join(O, 'ts_features.csv')).rename(columns={'key': 'id'}), on='id', how='left')
T = C[M['TSF']].fillna(pd.Series(M['med'])).values
C['rf5'] = np.mean([m.predict_proba(C[M['F5']].fillna(0).values)[:, 1] for m in rf5], 0)
C['ts'] = M['ts'].predict_proba(T)[:, 1]
C['et32'] = M['e33'].predict_proba(np.c_[C[M['F21']].fillna(0).values, T])[:, 1]
C['score'] = (np.sqrt(C.rf5 * C.ts) + C.et32) / 2; C['flag'] = (C.score >= M['thr']).astype(int)
C[['id', 'village', 'lon', 'lat', 'px', 'rf5', 'ts', 'et32', 'score', 'flag']].round(4).to_csv(os.path.join(O, 'scores_v2.csv'), index=False)
print(C.groupby('village').agg(patches=('id', 'size'), flagged=('flag', 'sum')).to_string())
