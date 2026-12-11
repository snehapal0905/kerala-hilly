"""Label sheets for the 2023->2025 back-test: Wayback 49999 (photo Dec 2022 / Jan 2023) vs 58924 (photo Jan / Apr 2025), patch in yellow.
usage: python v2_sheets.py outputs/v2/label_ids.txt -> outputs/v2/sheets/S_01.jpg ... (12 candidates per sheet)"""
import os, io, sys, math, json, threading, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'outputs', 'v2'); SD = os.path.join(OUT, 'sheets'); TD = os.path.join(OUT, 'tiles')
os.makedirs(SD, exist_ok=True); os.makedirs(TD, exist_ok=True)
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
C = pd.read_csv(os.path.join(OUT, 'cand_2023_2025.csv')).set_index('id')
G = {}
for f in json.load(open(os.path.join(OUT, 'cand_2023_2025.geojson')))['features']: G.setdefault(f['properties']['id'], []).append(f['geometry']['coordinates'][0])
BEF, AFT, Z, NT = '49999', '58924', 18, 2
loc = threading.local(); F = ImageFont.load_default(size=20)
def sess():
    if not hasattr(loc, 's'): loc.s = requests.Session(); loc.s.headers['User-Agent'] = 'geo-research-client'
    return loc.s
def txy(la, lo): n = 2 ** Z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def tile(rid, x, y):
    p = os.path.join(TD, '%s_%d_%d.jpg' % (rid, x, y))
    if os.path.exists(p): return Image.open(p).convert('RGB')
    for _ in range(3):
        try:
            r = sess().get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y, x), timeout=60)
            if r.ok and r.content[:2] in (b'\xff\xd8', b'\x89P'):
                im = Image.open(io.BytesIO(r.content)).convert('RGB'); im.save(p, quality=90); return im
        except Exception: pass
    return Image.new('RGB', (256, 256), (40, 40, 40))
def chip(rid, cid):
    r = C.loc[cid]; fx, fy = txy(r.lat, r.lon); x0, y0 = int(fx - NT / 2 + .5), int(fy - NT / 2 + .5)
    im = Image.new('RGB', (256 * NT, 256 * NT))
    for dx in range(NT):
        for dy in range(NT): im.paste(tile(rid, x0 + dx, y0 + dy), (dx * 256, dy * 256))
    d = ImageDraw.Draw(im)
    for ring in G[cid]: d.polygon([((txy(a, o)[0] - x0) * 256, (txy(a, o)[1] - y0) * 256) for o, a in ring], outline=(255, 220, 0), width=2)
    return im.resize((330, 330))
def pair(cid): return cid, chip(BEF, cid), chip(AFT, cid)
with ThreadPoolExecutor(8) as ex: P = list(ex.map(pair, ids))
for s in range(0, len(P), 12):
    o = Image.new('RGB', (3 * 690, 4 * 370), 'white'); d = ImageDraw.Draw(o)
    for j, (cid, b, a) in enumerate(P[s:s + 12]):
        x, y = (j % 3) * 690, (j // 3) * 370
        d.text((x + 8, y + 6), '%s   left 2022/23  |  right 2025' % cid, fill='black', font=F)
        o.paste(b, (x + 8, y + 32)); o.paste(a, (x + 346, y + 32))
    o.save(os.path.join(SD, 'S_%02d.jpg' % (s // 12 + 1)), quality=80)
print('sheets', (len(P) + 11) // 12)
