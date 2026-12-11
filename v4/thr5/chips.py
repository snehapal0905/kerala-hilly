"""Thrissur-5: chips for ALL candidates. Esri Wayback before/after + Sentinel-2 P0/P1 chips with patch outline. -> outputs/chips/<id>_{b,a,s0,s1}.jpg ; outputs/sample.csv"""
import os, io, json, math, requests, numpy as np, pandas as pd, rasterio
from PIL import Image, ImageDraw
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, 'data'); O = os.path.join(H, 'outputs'); CH = os.path.join(O, 'chips'); TD = os.path.join(H, '..', 'hill', 'outputs', 'tiles')  # shared tile cache
os.makedirs(CH, exist_ok=True); os.makedirs(TD, exist_ok=True)
C = pd.read_csv(os.path.join(O, 'cands.csv')); G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(O, 'cands.geojson')))['features']}
VP = {f['properties']['name']: f['properties'] for f in json.load(open(os.path.join(D, 'villages.geojson')))['features']}
BN = json.load(open(os.path.join(D, 'bands.json')))
if not os.path.exists(os.path.join(O, 'sample.csv')):
    C.assign(in_random=1).to_csv(os.path.join(O, 'sample.csv'), index=False)  # every candidate is checked
S = pd.read_csv(os.path.join(O, 'sample.csv'))
Z = 18; ses = requests.Session(); ses.headers['User-Agent'] = 'geo-research-client'
def wxy(la, lo): n = 2 ** Z * 256; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def tile(rid, x, y):
    p = os.path.join(TD, f'{rid}_{x}_{y}.jpg')
    if os.path.exists(p):
        try: return Image.open(p).convert('RGB')
        except Exception: os.remove(p)  # broken cache file -> fetch again
    for _ in range(6):
        try:
            q = ses.get(f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rid}/{Z}/{y}/{x}', timeout=30)
            if q.ok and q.content[:2] in (b'\xff\xd8', b'\x89P'):
                im = Image.open(io.BytesIO(q.content)).convert('RGB'); im.save(p, quality=92); return im
        except Exception: pass
    return Image.new('RGB', (256, 256), (60, 60, 60))
def rings(g): return g['coordinates'] if g['type'] == 'Polygon' else [r for p in g['coordinates'] for r in p]
def window(cid):
    R = rings(G[cid]); lo = [p[0] for r in R for p in r]; la = [p[1] for r in R for p in r]
    cx, cy = (min(lo) + max(lo)) / 2, (min(la) + max(la)) / 2
    half = max(70, (max(lo) - min(lo)) * 109500 / 2 + 35, (max(la) - min(la)) * 110600 / 2 + 35)
    return R, cx, cy, half
def esri(cid, rid, tag):
    out = os.path.join(CH, f'{cid}_{tag}.jpg')
    if os.path.exists(out): return
    R, cx, cy, half = window(cid)
    x0, y0 = wxy(cy + half / 110600, cx - half / 109500); x1, y1 = wxy(cy - half / 110600, cx + half / 109500)
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)
    m = Image.new('RGB', (256 * (tx1 - tx0 + 1), 256 * (ty1 - ty0 + 1)))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1): m.paste(tile(rid, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    d = ImageDraw.Draw(m)
    for r in R:
        pts = [(wxy(a, o)[0] - tx0 * 256, wxy(a, o)[1] - ty0 * 256) for o, a in r]; d.line(pts + [pts[0]], fill=(255, 235, 0), width=2)
    m.crop((int(x0 - tx0 * 256), int(y0 - ty0 * 256), int(x1 - tx0 * 256), int(y1 - ty0 * 256))).resize((400, 400), Image.LANCZOS).save(out, quality=88)
RS = {}
def s2(cid, v, k):
    out = os.path.join(CH, f'{cid}_s{k[-1]}.jpg')
    if os.path.exists(out): return
    if (v, k) not in RS: RS[(v, k)] = rasterio.open(os.path.join(D, f'{v}_{k}.tif'))
    ds = RS[(v, k)]; R, cx, cy, half = window(cid); to = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
    X, Y = to(cx, cy); h = max(half, 150)
    win = rasterio.windows.from_bounds(X - h, Y - h, X + h, Y + h, ds.transform)
    rgb = np.stack([ds.read(BN[k].index(b) + 1, window=win, boundless=True, fill_value=0) for b in ('B4', 'B3', 'B2')], -1).astype(np.float32) / 1e4
    img = Image.fromarray((np.clip(rgb / 0.18, 0, 1) ** 0.8 * 255).astype(np.uint8)).resize((400, 400), Image.NEAREST)
    d = ImageDraw.Draw(img); s = 400 / (2 * h)
    for r in R:
        pts = [((to(o, a)[0] - (X - h)) * s, ((Y + h) - to(o, a)[1]) * s) for o, a in r]; d.line(pts + [pts[0]], fill=(255, 235, 0), width=2)
    img.save(out, quality=88)
def job(r):
    p = VP[r.village]; esri(r.id, p['before_rid'], 'b'); esri(r.id, p['after_rid'], 'a')
with ThreadPoolExecutor(8) as ex: list(ex.map(job, [r for _, r in S.iterrows()]))
for _, r in S.iterrows(): s2(r.id, r.village, 'P0'); s2(r.id, r.village, 'P1')
print('chips done', len(S))
