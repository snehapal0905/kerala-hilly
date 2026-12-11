"""NASA OPERA DIST-ANN-HLS (30 m, annual vegetation disturbance from Landsat + Sentinel-2) for every labelled patch, years 2024 and 2025.
Per patch: mean & max of VEG/GEN anomaly, status, confidence, count; share of patch with any confirmed disturbance. -> opera_raw.csv"""
import os, json, ee, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='dynamic-baseline')
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(os.path.dirname(H))
A = pd.read_csv(os.path.join(W, 'v4', 'all.csv'), low_memory=False); A = A[A.y.notna() | (A.test == 'HILL')].copy(); A['key'] = A.test + ':' + A.id
SRC = {'HILL': 'v4/hill/outputs/cands.geojson', 'T1': 'v3/outputs/cands.geojson', 'T2': 'v3b/outputs/cands.geojson', 'T3': 'v3c/outputs/cands.geojson'}
G = {t: {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(W, p)))['features']} for t, p in SRC.items()}
C = ee.ImageCollection('OPERA/DIST/L3_DIST-ANN-HLS/V1')
B = ['VEG-DIST-STATUS', 'VEG-ANOM-MAX', 'VEG-DIST-CONF', 'VEG-DIST-COUNT', 'VEG-DIST-DUR', 'GEN-DIST-STATUS', 'GEN-ANOM-MAX', 'GEN-DIST-COUNT']
def yimg(y, reg):
    im = C.filterBounds(reg).filterDate(f'{y}-01-01', f'{y}-12-31').mosaic().select(B)
    im = im.updateMask(im.select('VEG-DIST-STATUS').neq(255)).unmask(0)
    st = im.select('VEG-DIST-STATUS')
    return im.addBands(st.gte(1).rename('any')).rename([b.replace('-', '_') + f'_{y}' for b in B] + [f'any_{y}'])
def job(vil):
    out = os.path.join(H, 'parts', f'{vil}.csv')
    if os.path.exists(out): return
    sub = A[A.village == vil]
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(G[r.test][r.id]).buffer(10), {'key': r.key}) for r in sub.itertuples()])
    reg = fc.geometry().bounds(); img = yimg(2024, reg).addBands(yimg(2025, reg))
    red = ee.Reducer.mean().combine(ee.Reducer.max(), sharedInputs=True)
    for t in range(4):
        try:
            res = img.reduceRegions(fc, red, 30, tileScale=4).getInfo()
            pd.DataFrame([f['properties'] for f in res['features']]).to_csv(out, index=False); print(vil, len(res['features']), flush=True); return
        except Exception as ex: print('retry', vil, str(ex)[:150], flush=True)
os.makedirs(os.path.join(H, 'parts'), exist_ok=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(job, sorted(A.village.unique())))
P = pd.concat([pd.read_csv(os.path.join(H, 'parts', f)) for f in os.listdir(os.path.join(H, 'parts'))], ignore_index=True)
P.to_csv(os.path.join(H, 'opera_raw.csv'), index=False); print('DONE', len(P))
