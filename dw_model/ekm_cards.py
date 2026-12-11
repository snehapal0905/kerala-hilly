"""Before/after card for every patch (and every random block): Wayback 2025 vs 2026 + Sentinel-2 Feb 2025 vs Feb 2026 + DW values.
-> outputs/ekm/cards/<id>.jpg, outputs/ekm/block_cards/<block>.jpg, outputs/ekm/<village>_all_patches.pdf"""
import os, io, sys, math, json, threading, numpy as np, pandas as pd, requests, rasterio
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data'); OUT = os.path.join(HERE, 'outputs', 'ekm')
CD, BD = os.path.join(OUT, 'cards'), os.path.join(OUT, 'block_cards'); os.makedirs(CD, exist_ok=True); os.makedirs(BD, exist_ok=True)
P = pd.read_csv(os.path.join(OUT, 'patches.csv')); BL = pd.read_csv(os.path.join(OUT, 'blocks.csv'))
GJ = {}
for f in json.load(open(os.path.join(OUT, 'patches.geojson')))['features']: GJ.setdefault(f['properties']['id'], []).append(f['geometry']['coordinates'][0])
wb = json.load(open(os.path.join(HERE, 'outputs', 'wayback.json'))); BEF, AFT = wb['wayback_before'], wb['wayback_after']
Z, NT = 18, 2; F = ImageFont.load_default(size=17); FB = ImageFont.load_default(size=21)
loc = threading.local()
def sess():
    if not hasattr(loc, 's'): loc.s = requests.Session(); loc.s.headers['User-Agent'] = 'geo-research-client'
    return loc.s
def txy(la, lo): n = 2 ** Z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def wayback(rid, la, lo, rings):
    fx, fy = txy(la, lo); x0, y0 = int(fx - NT / 2 + .5), int(fy - NT / 2 + .5); im = Image.new('RGB', (256 * NT, 256 * NT), (40, 40, 40))
    for dx in range(NT):
        for dy in range(NT):
            for _ in range(3):
                try:
                    r = sess().get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y0 + dy, x0 + dx), timeout=60)
                    if r.ok and r.content[:2] in (b'\xff\xd8', b'\x89P'): im.paste(Image.open(io.BytesIO(r.content)).convert('RGB'), (dx * 256, dy * 256))
                    break
                except Exception: pass
    d = ImageDraw.Draw(im)
    for ring in rings: d.polygon([((txy(a, o)[0] - x0) * 256, (txy(a, o)[1] - y0) * 256) for o, a in ring], outline=(255, 220, 0), width=3)
    return im
S2 = {}
def s2chip(v, lo, la, rings, yr):
    if v not in S2:
        r = rasterio.open(os.path.join(DATA, '%s_s2feb.tif' % v.replace(' ', '_'))); S2[v] = (r.read(), r.transform, Transformer.from_crs('EPSG:4326', r.crs, always_xy=True).transform)
    a, tr, f = S2[v]; x, y = f(lo, la); c, r_ = ~tr * (x, y); c, r_ = int(c), int(r_); h = 24
    k = 0 if yr == 2025 else 3; arr = np.zeros((2 * h, 2 * h, 3), 'u1')
    sub = a[k:k + 3, max(r_ - h, 0):r_ + h, max(c - h, 0):c + h].transpose(1, 2, 0); arr[:sub.shape[0], :sub.shape[1]] = sub
    im = Image.fromarray(arr).resize((256, 256), Image.NEAREST); d = ImageDraw.Draw(im); s = 256 / (2 * h)
    for ring in rings:
        pts = []
        for o, a_ in ring:
            xx, yy = f(o, a_); cc, rr = ~tr * (xx, yy); pts.append(((cc - (c - h)) * s, (rr - (r_ - h)) * s))
        d.polygon(pts, outline=(255, 220, 0), width=2)
    return im
def card(title, lines, la, lo, rings, v, path):
    w1, w2 = wayback(BEF[1], la, lo, rings).resize((440, 440)), wayback(AFT[1], la, lo, rings).resize((440, 440))
    s1, s2 = s2chip(v, lo, la, rings, 2025).resize((212, 212)), s2chip(v, lo, la, rings, 2026).resize((212, 212))
    o = Image.new('RGB', (1360, 560), 'white'); d = ImageDraw.Draw(o)
    d.text((10, 8), title, fill='black', font=FB)
    o.paste(w1, (10, 44)); o.paste(w2, (460, 44)); o.paste(s1, (912, 44)); o.paste(s2, (1134, 44))
    d.text((10, 488), 'Wayback %s (before)' % BEF[0], fill='black', font=F); d.text((460, 488), 'Wayback %s (after)' % AFT[0], fill='black', font=F)
    d.text((912, 258), 'S2 Feb 2025', fill='black', font=F); d.text((1134, 258), 'S2 Feb 2026', fill='black', font=F)
    for i, l in enumerate(lines): d.text((912, 290 + i * 24), l, fill='black', font=F)
    d.text((10, 516), 'Yellow outline = detected patch / test block. lon, lat %.6f, %.6f' % (lo, la), fill=(90, 90, 90), font=F)
    o.save(path, quality=85)
def do_patch(r):
    path = os.path.join(CD, '%s.jpg' % r.id)
    if os.path.exists(path): return
    lines = ['Area %d m2   confidence %s' % (r.area_m2, r.confidence), 'DW built Jan-Mar: %.2f -> %.2f' % (r.base_built, r.now_built),
             'rise %+.2f   Feb rise %+.2f' % (r.rise, r.feb_rise), 'DW trees %.2f -> %.2f' % (r.trees_base, r.trees_now),
             'Old-building overlap %d%%' % (100 * r.on_old_building_frac), 'Our 0.3 rule: %s' % ('NEW' if r.our_0_3_rule_flags else 'no'),
             'Our Jan-check rule: %s' % ('NEW' if r.our_jan_rule_flags else 'no'), 'Rule prediction: NEW BUILT-UP']
    card('%s  |  %s' % (r.id, r.village), lines, r.lat, r.lon, GJ[r.id], r.village, path)
def do_block(r):
    path = os.path.join(BD, '%s.jpg' % r.block)
    if os.path.exists(path): return
    lines = ['Random 100 m block', 'Ernakulam rule: %s' % ('DETECTED' if r.ekm_rule_detects else 'not detected'),
             'Pending (Nov only): %s' % ('yes' if r.ekm_pending else 'no'), 'Our 0.3 rule: %s' % ('detected' if r.our_0_3_rule_detects else 'no'),
             'Our Jan-check rule: %s' % ('detected' if r.our_jan_rule_detects else 'no')]
    card('%s  |  %s' % (r.block, r.village), lines, r.lat, r.lon, [json.loads(r.corners)], r.village, path)
with ThreadPoolExecutor(8) as ex:
    for i, _ in enumerate(ex.map(do_block, BL.itertuples()), 1): pass
    print('blocks done', flush=True)
    for i, _ in enumerate(ex.map(do_patch, P.itertuples()), 1):
        if i % 100 == 0: print('patches', i, flush=True)
for v, g in P.groupby('village'):
    ims = [Image.open(os.path.join(CD, '%s.jpg' % x)).convert('RGB') for x in g.id]
    ims[0].save(os.path.join(OUT, '%s_all_patches.pdf' % v.replace(' ', '_')), save_all=True, append_images=ims[1:], resolution=110)
print('done', len(P), 'patch cards', len(BL), 'block cards')
