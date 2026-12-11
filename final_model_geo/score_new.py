"""Score NEW villages with the saved final model. usage: python score_new.py <folder>
Needs <folder>/outputs/cands.csv (pipeline) and ts_features.csv (ts_for_new.py).
-> <folder>/outputs/scores_geo.csv : id, village, lon, lat, px, rf5, ts, score, flag (score >= 0.39) + per-village summary printed."""
import os, sys, json, joblib, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); cfg = json.load(open(os.path.join(H, 'config.json')))
rf5 = joblib.load(os.path.join(H, 'rf5.joblib')); ts = joblib.load(os.path.join(H, 'ts_et.joblib'))
O = os.path.join(sys.argv[1], 'outputs')
C = pd.read_csv(os.path.join(O, 'cands.csv')); T = pd.read_csv(os.path.join(O, 'ts_features.csv')).rename(columns={'key': 'id'})
C = C.merge(T, on='id', how='left')
C['rf5'] = np.mean([m.predict_proba(C[cfg['rf5_features']].fillna(0).values)[:, 1] for m in rf5], 0)
C['ts'] = ts.predict_proba(C[cfg['ts_features']].values.astype(float))[:, 1]
C['score'] = np.sqrt(C.rf5 * C.ts); C['flag'] = (C.score >= cfg['threshold']).astype(int)
C[['id', 'village', 'lon', 'lat', 'px', 'rf5', 'ts', 'score', 'flag']].round(4).to_csv(os.path.join(O, 'scores_geo.csv'), index=False)
print(C.groupby('village').agg(candidates=('id', 'size'), flagged=('flag', 'sum'), rf5_flag_035=('rf5', lambda s: int((s >= .35).sum()))).to_string())
print('saved', os.path.join(O, 'scores_geo.csv'))
