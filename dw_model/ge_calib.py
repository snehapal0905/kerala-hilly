import os, io, json, math, requests, numpy as np, pandas as pd, cv2
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs', 'v2'); TD = os.path.join(O, 'tiles')
SS = r'C:\Users\Sneha\AppData\Local\Temp\claude-chrome-screenshots-MRCdvp'
files = {int(f.split('-')[-1][:-4]): f for f in os.listdir(SS) if f.startswith('screenshot-')}
views = json.load(open(os.path.join(O, 'ge_views.json')))
log = pd.read_csv(os.path.join(O, 'ge_log.txt'), sep=' ', names=['v', 'f26', 'f25', 'base']).set_index('v')
Z = 18; ses = requests.Session(); ses.headers['User-Agent'] = 'geo-research-client'
def txy(la, lo): n = 2 ** Z * 256; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def tile(x, y, rid='58924'):
    p = os.path.join(TD, '%s_%d_%d.jpg' % (rid, x, y))
    if os.path.exists(p): return Image.open(p).convert('RGB')
    for _ in range(5):
      try:
        q = ses.get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y, x), timeout=30); break
      except Exception: pass
    im = Image.open(io.BytesIO(q.content)).convert('RGB'); im.save(p, quality=90); return im
MPP = 156543.03 * math.cos(math.radians(11.79)) / 2 ** Z  # esri m/px
def esri(lat, lon, half=450):
    fx, fy = txy(lat, lon); r = half / MPP
    tx0, ty0, tx1, ty1 = int((fx - r) // 256), int((fy - r) // 256), int((fx + r) // 256), int((fy + r) // 256)
    m = Image.new('RGB', (256 * (tx1 - tx0 + 1), 256 * (ty1 - ty0 + 1)))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1): m.paste(tile(tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    return np.asarray(m.convert("L"), np.float32), fx - tx0 * 256, fy - ty0 * 256
def edges(a): a = cv2.GaussianBlur(a, (0, 0), 1.5); return cv2.Laplacian(a, cv2.CV_32F, ksize=3)
res = []
for v in [int(a) for a in os.environ.get('VIEWS', ','.join(map(str, range(53)))).split(',')]:
    w = views[v]; E, ex, ey = esri(w['lat'], w['lon'])
    g = np.asarray(Image.open(os.path.join(SS, files[log.loc[v, 'f25' if log.loc[v, 'base'] == '2025-05-14' else 'f26']])).convert('L'), np.float32)
    best = (-1,)
    for s in np.arange(0.46, 0.66, 0.01):  # google saved m/px
        f = s / MPP; t = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        if t.shape[0] >= E.shape[0] or t.shape[1] >= E.shape[1]: continue
        r = cv2.matchTemplate(edges(E), edges(t), cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best[0]: best = (mx, s, loc, t.shape)
    mx, s, loc, sh = best
    # where does google crop pixel (280,128) land in esri, and offset from view centre (metres)
    gx, gy = loc[0] + 280 * s / MPP, loc[1] + 128 * s / MPP
    res.append(dict(view=v, corr=round(mx, 3), mpp=round(s, 3), dx_m=round((gx - ex) * MPP, 1), dy_m=round((gy - ey) * MPP, 1)))
    print(res[-1], flush=True)
pd.DataFrame(res).to_csv(os.path.join(O, 'ge_calib.csv'), index=False)
