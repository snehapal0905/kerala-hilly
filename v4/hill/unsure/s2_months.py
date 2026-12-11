"""Sentinel-2 monthly true-colour chips (Cloud Score+ cleaned median) for each UNSURE patch, Oct 2024 – May 2026, from Earth Engine.
-> photos/<id>_s2_<yyyy-mm>.png, s2.json"""
import os, json, requests, ee
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='dynamic-baseline')
H = os.path.dirname(os.path.abspath(__file__)); T5 = os.path.dirname(H); PH = os.path.join(H, 'photos')
S = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
U = S[S.claude_label == 'UNSURE']
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(T5, 'outputs', 'cands.geojson')))['features']}
CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
MONTHS = [f'{y}-{m:02d}' for y, m in [(2024, 10), (2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 6)]]
def one(args):
    cid, mo = args; out = os.path.join(PH, f'{cid}_s2_{mo}.png')
    if os.path.exists(out): return mo, True
    g = ee.Geometry(G[cid]); box = g.centroid().buffer(160).bounds()
    s = ee.Date(mo + '-01')
    col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(box).filterDate(s, s.advance(1, 'month')).linkCollection(CS, ['cs_cdf']) \
        .map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)))
    if col.size().getInfo() == 0: return mo, False
    im = col.select(['B4', 'B3', 'B2']).median()
    clear = im.select('B4').mask().reduceRegion(ee.Reducer.mean(), box, 10).get('B4').getInfo() or 0
    if clear < .6: return mo, False
    vis = im.visualize(min=0, max=1800, gamma=1.2).blend(ee.Image().paint(ee.FeatureCollection([ee.Feature(g)]), 0, 1).visualize(palette=['ffeb00']))
    url = vis.getThumbURL(dict(region=box, dimensions=200, format='png'))
    open(out, 'wb').write(requests.get(url, timeout=120).content); return mo, True
R = {}
for r in U.itertuples():
    with ThreadPoolExecutor(6) as ex: res = list(ex.map(one, [(r.id, m) for m in MONTHS]))
    R[r.id] = [m for m, ok in res if ok]; print(r.id, len(R[r.id]), 'clear months', flush=True)
json.dump(R, open(os.path.join(H, 's2.json'), 'w'))
