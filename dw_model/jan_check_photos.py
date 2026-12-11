"""Photo check of the best rule so far: 0.2-0.3 band counted as built in 2025 + median rule + January +15% check.
Random 30 hexes (>=2 new pixels) -> Wayback before/after chips -> outputs/jancheck_chips, jancheck_label_sheet.csv"""
import os, sys, io, math, json, numpy as np, pandas as pd, rasterio, requests, h3
from rasterio.features import geometry_mask
from shapely.geometry import shape, mapping
from shapely.ops import transform
from pyproj import Transformer
from PIL import Image, ImageDraw, ImageFont
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__)); DATA, OUT = os.path.join(HERE, 'data'), os.path.join(HERE, 'outputs')
D = os.path.join(OUT, 'jancheck_chips'); os.makedirs(D, exist_ok=True)
cols = ['village', 'built_2025', 'built_2026', 'crops_2025', 'crops_2026', 'ob_v3', 'ob_2023', 'valid', 'h3_r11']
px = pd.read_csv(os.path.join(OUT, 'pixel_table.csv.gz'), usecols=cols)
names = json.load(open(os.path.join(DATA, 'monthly_bands.json'))); want = [n for n in names if n.endswith('_01')]
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson'))); parts = []
for f in vfc['features']:
    v = f['properties']['village_name'].replace(' ', '_')
    with rasterio.open(os.path.join(DATA, '%s_y2025.tif' % v)) as ref: tr, crs, shp = ref.transform, ref.crs, (ref.height, ref.width)
    with rasterio.open(os.path.join(DATA, '%s_monthly.tif' % v)) as src:
        assert (src.height, src.width) == shp and src.transform == tr; a = src.read()
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    rr, cc = np.nonzero(~geometry_mask([mapping(transform(to_utm, shape(f['geometry'])))], shp, tr))
    parts.append(pd.DataFrame({n: a[names.index(n)][rr, cc] for n in want}))
mo = pd.concat(parts, ignore_index=True); assert len(mo) == len(px)
for n in want: px[n] = mo[n].values / (1.0 if n.startswith('n_') else 250.0)
px = px[px.valid].reset_index(drop=True)
b25, b26, c25, c26 = px.built_2025, px.built_2026, px.crops_2025, px.crops_2026
was_built = ((b25 >= 0.3) & (c25 < 0.2)) | ((b25 >= 0.2) & (b25 < 0.3) & (c25 < 0.10)) | (b25 >= 0.3)
opt1 = ~was_built & (b26 >= 0.3) & (c26 < c25)
okj = (px.n_2025_01 >= 1) & (px.n_2026_01 >= 1)
rel = opt1 & okj & (px.built_2026_01 >= 1.15 * px.built_2025_01 + 1e-6)
ab = opt1 & okj & (px.built_2026_01 - px.built_2025_01 >= 0.15)
print('Jan +15%% relative: %.1f ha | Jan +0.15 abs: %.1f ha' % (rel.sum() * .01, ab.sum() * .01))
new = rel if abs(rel.sum() * .01 - 113) < abs(ab.sum() * .01 - 113) else ab
onb = (px.ob_v3 > 0) | (px.ob_2023 >= 0.5)
g = px[new].assign(onb=onb[new]).groupby(['h3_r11', 'village']).agg(n=('onb', 'size'), on_old=('onb', 'mean')).reset_index()
print('rule area %.1f ha | hexes with any new px %d | with >=2 px %d' % (new.sum() * .01, len(g), (g.n >= 2).sum()))
print(g.village.value_counts().to_string())
samp = g[g.n >= 2].sample(30, random_state=7).reset_index(drop=True)
wb = json.load(open(os.path.join(OUT, 'wayback.json'))); BEF, AFT = wb['wayback_before'], wb['wayback_after']
S = requests.Session(); S.headers['User-Agent'] = 'geo-research-client'; Z, NT = 18, 2; font = ImageFont.load_default(size=18)
def txy(la, lo): n = 2 ** Z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def chip(rid, la, lo, ring):
    fx, fy = txy(la, lo); x0, y0 = int(fx - NT / 2 + .5), int(fy - NT / 2 + .5); im = Image.new('RGB', (256 * NT, 256 * NT), (40, 40, 40))
    for dx in range(NT):
        for dy in range(NT):
            r = S.get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y0 + dy, x0 + dx), timeout=60)
            if r.ok and r.content[:2] in (b'\xff\xd8', b'\x89P'): im.paste(Image.open(io.BytesIO(r.content)).convert('RGB'), (dx * 256, dy * 256))
    ImageDraw.Draw(im).polygon([((txy(a, o)[0] - x0) * 256, (txy(a, o)[1] - y0) * 256) for a, o in ring], outline=(255, 40, 40), width=3); return im
rows = []
for i, r in enumerate(samp.itertuples(), 1):
    la, lo = h3.cell_to_latlng(r.h3_r11); ring = h3.cell_to_boundary(r.h3_r11)
    p = [chip(BEF[1], la, lo, ring), chip(AFT[1], la, lo, ring)]; W = 512
    o = Image.new('RGB', (W * 2 + 8, W + 30), 'white'); o.paste(p[0], (0, 0)); o.paste(p[1], (W + 8, 0))
    ImageDraw.Draw(o).text((6, W + 6), 'J%02d | %s | %d px | before %s  after %s | %.5f,%.5f' % (i, r.village, r.n, BEF[0], AFT[0], la, lo), fill='black', font=font)
    nm = 'J%02d_%s.jpg' % (i, r.h3_r11); o.save(os.path.join(D, nm), quality=85)
    rows.append(dict(n=i, h3_r11=r.h3_r11, village=r.village, n_px=r.n, on_old_bldg_frac=round(r.on_old, 2), lat=round(la, 6), lon=round(lo, 6), image=nm, label='', note=''))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'jancheck_label_sheet.csv'), index=False)
ims = [Image.open(os.path.join(D, x['image'])) for x in rows]
for k in range(0, len(ims), 3):
    gg = ims[k:k + 3]; w, h = gg[0].size; s = .6; W2, H2 = int(w * s), int(h * s); o = Image.new('RGB', (W2, H2 * len(gg)), 'white')
    for j, im in enumerate(gg): o.paste(im.resize((W2, H2)), (0, j * H2))
    o.save(os.path.join(D, 'sheet_%02d.jpg' % (k // 3 + 1)), quality=82)
print('done', len(rows))
