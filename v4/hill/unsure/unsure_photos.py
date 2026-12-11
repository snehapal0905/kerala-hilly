"""For each UNSURE patch: every distinct Esri Wayback photo since 2022 (deduplicated), with the real capture date from the
Wayback metadata service, plus Sentinel-2 monthly chips from Earth Engine. -> photos/<id>_<n>.jpg, photos.json"""
import os, io, json, math, hashlib, requests, sys
import pandas as pd
from PIL import Image, ImageDraw
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); T5 = os.path.dirname(H); PH = os.path.join(H, 'photos'); TD = os.path.join(T5, 'outputs', 'tiles')
os.makedirs(PH, exist_ok=True)
S = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
U = S[S.claude_label == 'UNSURE']
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(T5, 'outputs', 'cands.geojson')))['features']}
C = json.load(open(os.path.join(H, 'wbconfig.json')))
REL = sorted([(v['itemTitle'][-11:-1], k, v['metadataLayerUrl']) for k, v in C.items() if v['itemTitle'][-11:-1] >= '2022-01-01'])
Z = 18; ses = requests.Session(); ses.headers['User-Agent'] = 'geo-research-client'
def wxy(la, lo): n = 2 ** Z * 256; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def tile(rid, x, y):
    p = os.path.join(TD, f'{rid}_{x}_{y}.jpg')
    if os.path.exists(p):
        try: return Image.open(p).convert('RGB')
        except Exception: os.remove(p)
    for _ in range(5):
        try:
            q = ses.get(f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rid}/{Z}/{y}/{x}', timeout=30)
            if q.ok and q.content[:2] in (b'\xff\xd8', b'\x89P'):
                im = Image.open(io.BytesIO(q.content)).convert('RGB'); im.save(p, quality=92); return im
        except Exception: pass
    return None
def rings(g): return g['coordinates'] if g['type'] == 'Polygon' else [r for p in g['coordinates'] for r in p]
def chip(cid, rid):
    R = rings(G[cid]); lo = [p[0] for r in R for p in r]; la = [p[1] for r in R for p in r]
    cx, cy = (min(lo) + max(lo)) / 2, (min(la) + max(la)) / 2
    half = max(70, (max(lo) - min(lo)) * 109500 / 2 + 35, (max(la) - min(la)) * 110600 / 2 + 35)
    x0, y0 = wxy(cy + half / 110600, cx - half / 109500); x1, y1 = wxy(cy - half / 110600, cx + half / 109500)
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)
    m = Image.new('RGB', (256 * (tx1 - tx0 + 1), 256 * (ty1 - ty0 + 1)))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            t = tile(rid, tx, ty)
            if t is None: return None
            m.paste(t, ((tx - tx0) * 256, (ty - ty0) * 256))
    m = m.crop((int(x0 - tx0 * 256), int(y0 - ty0 * 256), int(x1 - tx0 * 256), int(y1 - ty0 * 256))).resize((520, 520), Image.LANCZOS)
    d = ImageDraw.Draw(m); s = 520 / (x1 - x0)
    for r in R:
        pts = [((wxy(a, o)[0] - x0) * s, (wxy(a, o)[1] - y0) * s) for o, a in r]; d.line(pts + [pts[0]], fill=(255, 235, 0), width=2)
    return m
def capture_date(url, lon, lat):
    # metadata layers are per zoom; layer 0 = most detailed. Returns real capture date + source + resolution.
    for lyr in range(0, 9):
        try:
            q = ses.get(f'{url}/{lyr}/query', params=dict(geometry=f'{lon},{lat}', geometryType='esriGeometryPoint', inSR=4326, spatialRel='esriSpatialRelIntersects',
                                                       outFields='SRC_DATE2,NICE_DESC,SRC_RES,SRC_ACC', returnGeometry='false', f='json'), timeout=30).json()
            if q.get('features'):
                a = q['features'][0]['attributes']; d = a.get('SRC_DATE2')
                import datetime; ds = datetime.datetime.utcfromtimestamp(d / 1000).strftime('%Y-%m-%d') if d else '?'
                return ds, a.get('NICE_DESC') or '', a.get('SRC_RES')
        except Exception: pass
    return '?', '', None
OUT = {}
for r in U.itertuples():
    with ThreadPoolExecutor(8) as ex: ims = list(ex.map(lambda t: chip(r.id, t[1]), REL))
    seen, keep = {}, []
    for (rel, rid, murl), im in zip(REL, ims):
        if im is None: continue
        h = hashlib.md5(im.resize((64, 64)).tobytes()).hexdigest()
        if h in seen: continue
        seen[h] = rid; keep.append((rel, rid, murl, im))
    items = []
    for n, (rel, rid, murl, im) in enumerate(keep):
        f = f'{r.id}_{n:02d}.jpg'; im.save(os.path.join(PH, f), quality=88)
        cd, src, res = capture_date(murl, r.lon, r.lat)
        items.append(dict(file=f, release=rel, rid=rid, captured=cd, source=src, res=res))
    OUT[r.id] = dict(id=r.id, village=r.village, lon=r.lon, lat=r.lat, px=int(r.px), rf21=r.rf21, rf5=r.rf5, wayback=items)
    print(r.id, len(items), 'distinct photos:', [i['captured'] for i in items], flush=True)
json.dump(OUT, open(os.path.join(H, 'photos.json'), 'w'), indent=1)
