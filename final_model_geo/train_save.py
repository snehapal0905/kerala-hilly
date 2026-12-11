"""FINAL MODEL (9 Dec 2026): score = sqrt(RF5 x TS), flag when score >= 0.39.
  RF5 = deployed RF5: RandomForest 500 trees x 5 seeds, min_samples_leaf 3, max_features sqrt, balanced; trained on Test 1 (234 labels);
        features d_bright, feb, base, old_in, d_vv (missing -> 0). Unchanged from before.
  TS  = ExtraTrees 500 trees, min_samples_leaf 3, max_features sqrt, balanced, on 12 monthly time-series features (ts_*);
        trained on ALL labelled patches: 680 (Tests 1-3) + 838 hilly-5 with the user's corrected labels (labels_840_final2.csv).
Saves rf5.joblib, ts_et.joblib, config.json in this folder."""
import os, json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(H); V4 = os.path.join(W, 'v4')
A = pd.read_csv(os.path.join(V4, 'all.csv'), low_memory=False); A['key'] = A.test + ':' + A.id
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
T1 = A[(A.test == 'T1') & A.y.notna()]
rf5 = [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(T1[F5].fillna(0).values, T1.y.astype(int).values) for s in range(5)]
FL = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final2.csv'))[['id', 'final2']]
Hh = A[A.test == 'HILL'].drop(columns='y').merge(FL, on='id'); Hh = Hh[Hh.final2 != 'UNSURE'].copy(); Hh['y'] = Hh.final2.isin(['NEW', 'CLEARED']).astype(int)
P = pd.concat([A[(A.test != 'HILL') & A.y.notna()], Hh], ignore_index=True)
TSF = pd.read_csv(os.path.join(V4, 'ts', 'ts_features.csv')); P = P.merge(TSF, on='key', how='left')
TS = [c for c in TSF.columns if c.startswith('ts_')]
ts = make_pipeline(SimpleImputer(strategy='median'), ExtraTreesClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=-1)).fit(P[TS].values.astype(float), P.y.astype(int).values)
joblib.dump(rf5, os.path.join(H, 'rf5.joblib')); joblib.dump(ts, os.path.join(H, 'ts_et.joblib'))
cfg = dict(name='RF5 x TS geometric mean', date='2026-12-09', formula='score = sqrt(rf5 * ts)', threshold=0.39, rf5_features=F5, rf5_missing='0', ts_features=TS,
           rf5_training='Test 1, 234 labels', ts_training=f'{len(P)} labels: Tests 1-3 (680) + hilly 5 corrected ({len(Hh)})',
           period=dict(before='Oct 2024 - Mar 2025 (TS baseline); RF5 blocks Nov 2024-Mar 2025 vs Nov 2025-Mar 2026', after='Apr 2025 - May 2026', end='Nov 2025 - May 2026'),
           hilly5_result='TP 117, FP 29, FN 75, TN 618 (precision 80%, recall 61%) with corrected labels; TS part was out-of-village there',
           note='Threshold 0.39 was chosen on the hilly 5 villages. New villages are the real test.')
json.dump(cfg, open(os.path.join(H, 'config.json'), 'w'), indent=2); print(json.dumps(cfg, indent=2))
