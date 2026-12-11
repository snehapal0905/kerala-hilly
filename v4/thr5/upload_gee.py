"""Upload Thrissur-5 villages and the 178 scored + checked patches to Earth Engine assets (project dynamic-baseline)."""
import os, json, ee, pandas as pd
ee.Initialize(project='dynamic-baseline')
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
ROOT = 'projects/dynamic-baseline/assets/thrissur5'
try: ee.data.getAsset(ROOT)
except Exception: ee.data.createAsset({'type': 'FOLDER'}, ROOT)
S = pd.read_csv(os.path.join(O, 'scores.csv')).merge(pd.read_csv(os.path.join(O, 'labels.csv'))[['id', 'label']], on='id')
def res(m, t):
    real, un, f = S.label.isin(['NEW', 'CLEARED']), S.label == 'UNSURE', S[m] >= t
    return pd.Series(['UNSURE' if u else 'TP' if a and b else 'FP' if a else 'FN' if b else 'TN' for u, a, b in zip(un, f, real)])
for k, (m, t) in {'r_s5_07': ('s5', .7), 'r_s5_05': ('s5', .5), 'r_rf21_05': ('rf21', .5), 'r_rf21_07': ('rf21', .7), 'r_rf5_05': ('rf5', .5), 'r_rf5_07': ('rf5', .7)}.items(): S[k] = res(m, t)
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(O, 'cands.geojson')))['features']}
cols = ['id', 'village', 'px', 's5', 'rf21', 'rf5', 'label', 'r_s5_07', 'r_s5_05', 'r_rf21_05', 'r_rf21_07', 'r_rf5_05', 'r_rf5_07', 'lon', 'lat']
P = ee.FeatureCollection([ee.Feature(ee.Geometry(G[r['id']]), {k: (round(float(r[k]), 4) if k in ('s5', 'rf21', 'rf5', 'lon', 'lat') else int(r[k]) if k == 'px' else str(r[k])) for k in cols}) for _, r in S.iterrows()])
V = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), f['properties']) for f in json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']])
for name, fc in (('patches', P), ('villages', V)):
    aid = f'{ROOT}/{name}'
    try: ee.data.deleteAsset(aid)
    except Exception: pass
    t = ee.batch.Export.table.toAsset(collection=fc, description='thr5_' + name, assetId=aid); t.start(); print('started', aid, t.id)
