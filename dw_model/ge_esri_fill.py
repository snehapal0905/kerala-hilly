"""For candidates with no May-2025 Google photo: Esri Wayback 2025 (baseline) vs Google 16-Feb-2026."""
import os, io, json, math, requests, pandas as pd
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs', 'v2'); TD = os.path.join(O, 'tiles'); D = os.path.join(O, 'ge2026')
SS = r'C:\Users\Sneha\AppData\Local\Temp\claude-chrome-screenshots-MRCdvp'
files = {int(f.split('-')[-1][:-4]): f for f in os.listdir(SS) if f.startswith('screenshot-')}
views = json.load(open(os.path.join(O, 'ge_views.json')))
log = pd.read_csv(os.path.join(O, 'ge_log.txt'), sep=' ', names=['v', 'f26', 'f25', 'base']).set_index('v')
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(O, 'cand_2025_2026.geojson')))['features']}
E = pd.read_csv(os.path.join(O, 'cand2526_esri_dates.csv')).set_index('id')
L = pd.read_csv(os.path.join(O, 'ge2026_labels.csv'))
Z = 18; ses = requests.Session(); ses.headers['User-Agent'] = 'geo-research-client'
def txy(la, lo): n = 2 ** Z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def tile(x, y, rid='58924'):
    p = os.path.join(TD, '%s_%d_%d.jpg' % (rid, x, y))
    if os.path.exists(p): return Image.open(p).convert('RGB')
    q = ses.get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y, x), timeout=60)
    im = Image.open(io.BytesIO(q.content)).convert('RGB'); im.save(p, quality=90); return im
K = 0.8 / 0.576
rows = []
for _, r in L[L.label == 'NO-2025-PHOTO'].iterrows():
    cid = r.id; v = views[r.view]; g = G[cid]
    rings = g['coordinates'] if g['type'] == 'Polygon' else [p[0] for p in g['coordinates']]
    lons = [p[0] for q in rings for p in q]; lats = [p[1] for q in rings for p in q]
    clo, cla = (min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2
    half_m = max(43, (max(lons) - min(lons)) * 108975 / 2 + 18, (max(lats) - min(lats)) * 110600 / 2 + 18)
    # Esri chip
    dlo = half_m / 108975; dla = half_m / 110600
    x0, y1 = txy(cla + dla, clo - dlo); x1, y0 = txy(cla - dla, clo + dlo)
    tx0, ty0 = int(x0), int(y1); tx1, ty1 = int(x1), int(y0)
    m = Image.new('RGB', (256 * (tx1 - tx0 + 1), 256 * (ty1 - ty0 + 1)))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1): m.paste(tile(tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    d = ImageDraw.Draw(m)
    for q in rings: d.line([((txy(a, o)[0] - tx0) * 256, (txy(a, o)[1] - ty0) * 256) for o, a in q] + [((txy(q[0][1], q[0][0])[0] - tx0) * 256, (txy(q[0][1], q[0][0])[1] - ty0) * 256)], fill=(255, 255, 0), width=2)
    esri = m.crop((int((x0 - tx0) * 256), int((y1 - ty0) * 256), int((x1 - tx0) * 256), int((y0 - ty0) * 256))).resize((300, 300))
    # Google 2026 chip
    im = Image.open(os.path.join(SS, files[log.loc[r.view, 'f26']])).convert('RGB'); d = ImageDraw.Draw(im)
    P = [[(280 + ((o - v['lon']) * 108975 + 41) / .55, 128 + (-(a - v['lat']) * 110600 + 5) / .55) for o, a in q] for q in rings]
    for q in P: d.line(q + [q[0]], fill=(255, 255, 0), width=1)
    cx, cy = 280 + ((clo - v['lon']) * 108975 + 41) / .55, 128 + (-(cla - v['lat']) * 110600 + 5) / .55; hw = half_m / .55
    goog = im.crop((int(cx - hw), int(cy - hw), int(cx + hw), int(cy + hw))).resize((300, 300))
    out = Image.new('RGB', (610, 330), 'white'); out.paste(esri, (0, 30)); out.paste(goog, (310, 30))
    ImageDraw.Draw(out).text((5, 8), f"{cid} score {r.score:.2f}  LEFT Esri {E.loc[cid, 'esri_latest']}  RIGHT Google 2026-02-16", fill='black')
    out.save(os.path.join(D, f"{cid}_esri.png")); rows.append(dict(id=cid, esri=E.loc[cid, 'esri_latest'], score=r.score))
R = pd.DataFrame(rows); print(R.to_string())
for g0 in range(0, len(R), 6):
    s = Image.new('RGB', (1220, 990), 'white')
    for i, cid in enumerate(R.id[g0:g0 + 6]): s.paste(Image.open(os.path.join(D, f"{cid}_esri.png")), ((i % 2) * 610, (i // 2) * 330))
    s.save(os.path.join(D, f"esheet_{g0 // 6}.png"))
