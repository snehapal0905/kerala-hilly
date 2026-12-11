"""Context features: where do people build? Google Open Buildings Temporal (4 m, yearly 2016-2023).
For each labelled patch: building presence inside, in a 0-100 m ring, 100-300 m ring; building count within 300 m;
growth 2020->2023 within 300 m (local construction momentum). -> ctx_raw.csv"""
import os, json, ee, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='dynamic-baseline')
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(os.path.dirname(H))
A = pd.read_csv(os.path.join(W, 'v4', 'all.csv'), low_memory=False); A = A[A.y.notna() | (A.test == 'HILL')]
SRC = {'HILL': 'v4/hill/outputs/cands.geojson', 'T1': 'v3/outputs/cands.geojson', 'T2': 'v3b/outputs/cands.geojson', 'T3': 'v3c/outputs/cands.geojson'}
G = {t: {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(W, p)))['features']} for t, p in SRC.items()}
A['key'] = A.test + ':' + A.id
C = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1')
def yr(y, reg): return C.filterBounds(reg).filterDate(f'{y}-01-01', f'{y+1}-01-01').mosaic()
def job(vil):
    out = os.path.join(H, 'parts', f'{vil}.csv')
    if os.path.exists(out): return
    sub = A[A.village == vil]; feats = []
    for r in sub.itertuples():
        g = ee.Geometry(G[r.test][r.id])
        feats += [ee.Feature(g, {'key': r.key, 'region': 'in'}),
                  ee.Feature(g.buffer(100).difference(g, 1), {'key': r.key, 'region': 'r100'}),
                  ee.Feature(g.buffer(300).difference(g.buffer(100), 1), {'key': r.key, 'region': 'r300'}),
                  ee.Feature(g.buffer(300), {'key': r.key, 'region': 'b300'})]
    fc = ee.FeatureCollection(feats); reg = fc.geometry().bounds()
    i23, i20 = yr(2023, reg), yr(2020, reg)
    img = ee.Image.cat([i23.select('building_presence').rename('p23'), i20.select('building_presence').rename('p20'),
                        i23.select('building_fractional_count').rename('c23'), i20.select('building_fractional_count').rename('c20')]).unmask(0)
    red = ee.Reducer.mean().combine(ee.Reducer.sum(), sharedInputs=True)
    for t in range(4):
        try:
            res = img.reduceRegions(fc, red, 4, tileScale=4).getInfo()
            pd.DataFrame([f['properties'] for f in res['features']]).to_csv(out, index=False); print(vil, len(res['features']), flush=True); return
        except Exception as ex: print('retry', vil, str(ex)[:150], flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(job, sorted(A.village.unique())))
P = pd.concat([pd.read_csv(os.path.join(H, 'parts', f)) for f in os.listdir(os.path.join(H, 'parts'))], ignore_index=True)
P.to_csv(os.path.join(H, 'ctx_raw.csv'), index=False); print('DONE', len(P))
