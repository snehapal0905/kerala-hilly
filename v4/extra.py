"""Extra per-patch features from GEE (server-side reduceRegions on candidate polygons).
usage: python extra.py <set_name> <cands.geojson>  -> extra_<set>.csv
Features: AlphaEarth embedding 2024/2025 (mean vectors + pixel cosine sim mean/min/p10), DW all-class period means P0/P1,
GLO30 elevation/slope, S2 B8 texture (focal std 3x3) P0/P1."""
import sys, json, ee, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='dynamic-baseline')
name, path = sys.argv[1], sys.argv[2]
F = json.load(open(path))['features']
reg = ee.Geometry.Rectangle([min(c[0] for f in F for r in (f['geometry']['coordinates'] if f['geometry']['type']=='Polygon' else [x for p in f['geometry']['coordinates'] for x in p]) for c in r) - .01,
                             min(c[1] for f in F for r in (f['geometry']['coordinates'] if f['geometry']['type']=='Polygon' else [x for p in f['geometry']['coordinates'] for x in p]) for c in r) - .01,
                             max(c[0] for f in F for r in (f['geometry']['coordinates'] if f['geometry']['type']=='Polygon' else [x for p in f['geometry']['coordinates'] for x in p]) for c in r) + .01,
                             max(c[1] for f in F for r in (f['geometry']['coordinates'] if f['geometry']['type']=='Polygon' else [x for p in f['geometry']['coordinates'] for x in p]) for c in r) + .01])
E = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterBounds(reg)
e4 = E.filterDate('2024-01-01', '2025-01-01').mosaic(); e5 = E.filterDate('2025-01-01', '2026-01-01').mosaic()
A = ['A%02d' % i for i in range(64)]
sim = e4.multiply(e5).reduce(ee.Reducer.sum()).rename('esim')
emb = e4.select(A, ['e4_%02d' % i for i in range(64)]).addBands(e5.select(A, ['e5_%02d' % i for i in range(64)]))
cls = ['water', 'trees', 'grass', 'crops', 'shrub_and_scrub', 'built', 'bare']
def dw(s, e, tag): return ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(reg).filterDate(s, e).select(cls).mean().rename([f'{tag}_{c[:5]}' for c in cls])
dwi = dw('2024-11-01', '2025-04-01', 'p0').addBands(dw('2025-11-01', '2026-04-01', 'p1'))
S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(reg).linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf'])
def tex(s, e, tag):
    b8 = S2.filterDate(s, e).map(lambda i: i.updateMask(i.select('cs_cdf').gte(0.6))).select('B8').median().divide(1e4)
    return b8.reduceNeighborhood(ee.Reducer.stdDev(), ee.Kernel.square(1)).rename(f'{tag}_tex')
dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(reg).select('DEM').mosaic().setDefaultProjection('EPSG:4326', None, 30)
img = ee.Image.cat([emb, dwi, tex('2024-11-01', '2025-04-01', 'p0'), tex('2025-11-01', '2026-04-01', 'p1'), dem.rename('elev'), ee.Terrain.slope(dem).rename('slope30')])
red = ee.Reducer.mean()
simred = ee.Reducer.mean().combine(ee.Reducer.min(), '', True).combine(ee.Reducer.percentile([10]), '', True)
def chunk(fs):
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), {'id': f['properties']['id']}) for f in fs])
    a = img.reduceRegions(fc, red, 10).getInfo()['features']
    b = sim.reduceRegions(fc, simred, 10).getInfo()['features']
    return [dict(x['properties'], **{k: v for k, v in y['properties'].items() if k != 'id'}) for x, y in zip(a, b)]
B = [F[i:i + 120] for i in range(0, len(F), 120)]
with ThreadPoolExecutor(4) as ex: R = [r for part in ex.map(chunk, B) for r in part]
D = pd.DataFrame(R); D.to_csv(f'extra_{name}.csv', index=False); print(name, D.shape, D.isna().mean().max().round(3))
