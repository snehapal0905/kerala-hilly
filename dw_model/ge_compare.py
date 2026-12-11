"""Draw candidate outlines on Google Earth 2026 / 2025 crops and make per-candidate pairs."""
import os, json, pandas as pd
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs', 'v2'); D = os.path.join(O, 'ge2026')
SS = r'C:\Users\Sneha\AppData\Local\Temp\claude-chrome-screenshots-MRCdvp'
files = {int(f.split('-')[-1][:-4]): f for f in os.listdir(SS) if f.startswith('screenshot-')}
views = json.load(open(os.path.join(O, 'ge_views.json')))
log = pd.read_csv(os.path.join(O, 'ge_log.txt'), sep=' ', names=['v', 'f26', 'f25', 'base'])
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(O, 'cand_2025_2026.geojson')))['features']}
S = pd.read_csv(os.path.join(O, 'shortlist_2025_2026.csv')).set_index('id')
K = 0.8 / 0.576
DX, DY, SM = -41.0, -5.0, 0.55  # fitted vs Esri: google centre is 41 m W / 5 m N of view centre, 0.55 m/px
def px(lon, lat, v): return (280 + ((lon - v['lon']) * 108975 - DX) / SM, 128 + (-(lat - v['lat']) * 110600 - DY) / SM)
rows = []
for _, r in log.iterrows():
    v = views[r.v]
    for cid in v['ids']:
        rings = G[cid]['coordinates'] if G[cid]['type'] == 'Polygon' else [p[0] for p in G[cid]['coordinates']]
        pts = [[px(x, y, v) for x, y in ring] for ring in rings]
        xs = [p[0] for ring in pts for p in ring]; ys = [p[1] for ring in pts for p in ring]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        pair = []
        for key in ('f26', 'f25'):
            im = Image.open(os.path.join(SS, files[r[key]])).convert('RGB'); d = ImageDraw.Draw(im)
            for ring in pts: d.line(ring + [ring[0]], fill=(255, 255, 0), width=1)
            hw = max(60, (max(xs) - min(xs)) / 2 + 25, (max(ys) - min(ys)) / 2 + 25); b = (int(cx - hw), int(cy - hw), int(cx + hw), int(cy + hw))
            pair.append(im.crop(b).resize((300, 300), Image.LANCZOS))
        out = Image.new('RGB', (610, 330), 'white'); out.paste(pair[1], (0, 30)); out.paste(pair[0], (310, 30))
        d = ImageDraw.Draw(out); sc = S.loc[cid, 'score']
        d.text((5, 8), f"{cid}  score {sc:.2f}   LEFT: {r.base}   RIGHT: 2026-02-16", fill='black')
        out.save(os.path.join(D, f"{cid}.png"))
        rows.append(dict(id=cid, view=r.v, base_date=r.base, score=round(sc, 3), flagged_06=sc >= .6, flagged_07=sc >= .7,
                         in_frame=bool(0 <= cx < 560 and 0 <= cy < 256)))
pd.DataFrame(rows).to_csv(os.path.join(O, 'ge2026_candidates.csv'), index=False)
print(pd.DataFrame(rows).groupby('base_date').agg(n=('id', 'size'), f06=('flagged_06', 'sum'), f07=('flagged_07', 'sum')))
print(pd.DataFrame(rows).query('not in_frame'))
