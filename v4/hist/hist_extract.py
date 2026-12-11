"""HISTORY: monthly series Jan 2019 - Sep 2024 (same method as ts_extract) for harmonic baselines (CCDC-style) for every labelled patch (680 training + 840 hilly).
Per month: Sentinel-2 (Cloud Score+ >= 0.6) median NDVI, BSI, brightness, clear fraction; Sentinel-1 VV, VH median (dB).
Same values for a ring 20-80 m around the patch (neighbourhood), so area-wide effects (monsoon, haze) can be cancelled.
-> ts_raw.csv (key, month, region[patch/ring], values)"""
import os, json, ee, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='dynamic-baseline')
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(os.path.dirname(H))
A = pd.read_csv(os.path.join(W, 'v4', 'all.csv'), low_memory=False); A = A[A.y.notna() | (A.test == 'HILL')]
SRC = {'HILL': 'v4/hill/outputs/cands.geojson', 'T1': 'v3/outputs/cands.geojson', 'T2': 'v3b/outputs/cands.geojson', 'T3': 'v3c/outputs/cands.geojson'}
G = {t: {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(W, p)))['features']} for t, p in SRC.items()}
A['key'] = A.test + ':' + A.id
MONTHS = [f'{y}-{m:02d}' for y in range(2019, 2025) for m in range(1, 13) if f'{y}-{m:02d}' < '2024-10']
CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
def month_img(mo, region):
    s = ee.Date(mo + '-01'); e = s.advance(1, 'month')
    s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(s, e).linkCollection(CS, ['cs_cdf']) \
        .map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)).select(['B2', 'B3', 'B4', 'B8', 'B11']).divide(10000))
    m = s2.median()
    ndvi = m.normalizedDifference(['B8', 'B4']).rename('ndvi')
    bsi = m.expression('((b11+b4)-(b8+b2))/((b11+b4)+(b8+b2))', {'b11': m.select('B11'), 'b4': m.select('B4'), 'b8': m.select('B8'), 'b2': m.select('B2')}).rename('bsi')
    br = m.select(['B2', 'B3', 'B4']).reduce(ee.Reducer.mean()).rename('bright')
    clear = m.select('B4').mask().rename('clear').unmask(0)
    s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region).filterDate(s, e).filter(ee.Filter.eq('instrumentMode', 'IW')) \
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')).select(['VV', 'VH'])
    s1m = ee.Image(ee.Algorithms.If(s1.size().gt(0), s1.median(), ee.Image.constant([0, 0]).rename(['VV', 'VH']).updateMask(0)))
    return ee.Image.cat([ndvi, bsi, br, clear, s1m.select('VV').rename('vv'), s1m.select('VH').rename('vh')])
def job(args):
    vil, mo = args; out = os.path.join(H, 'parts', f'{vil}_{mo}.csv')
    if os.path.exists(out): return
    sub = A[A.village == vil]; feats = []
    for r in sub.itertuples():
        g = ee.Geometry(G[r.test][r.id]); feats.append(ee.Feature(g, {'key': r.key, 'region': 'patch'}))
        feats.append(ee.Feature(g.buffer(80).difference(g.buffer(20), 1), {'key': r.key, 'region': 'ring'}))
    fc = ee.FeatureCollection(feats)
    for t in range(4):
        try:
            res = month_img(mo, fc.geometry().bounds()).reduceRegions(fc, ee.Reducer.mean(), 10, tileScale=4).getInfo()
            rows = [dict(f['properties'], month=mo) for f in res['features']]
            pd.DataFrame(rows).to_csv(out, index=False); print(vil, mo, len(rows), flush=True); return
        except Exception as ex: print('retry', vil, mo, str(ex)[:120], flush=True)
os.makedirs(os.path.join(H, 'parts'), exist_ok=True)
jobs = [(v, m) for v in sorted(A.village.unique()) for m in MONTHS]
print('patches', len(A), 'villages', A.village.nunique(), 'jobs', len(jobs), flush=True)
with ThreadPoolExecutor(10) as ex: list(ex.map(job, jobs))
P = pd.concat([pd.read_csv(os.path.join(H, 'parts', f)) for f in os.listdir(os.path.join(H, 'parts'))], ignore_index=True)
P.to_csv(os.path.join(H, 'hist_raw.csv'), index=False); print('DONE rows', len(P), 'missing jobs', len(jobs) - len(os.listdir(os.path.join(H, 'parts'))))
