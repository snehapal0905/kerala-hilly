"""
Steps 3-6 (local): Deepti's pixel rules -> pixel table -> H3 hex table -> stratified label sample + Wayback chips.
Usage:  python dw_table.py            (needs data/*_y2025.tif, *_y2026.tif, *_static.tif from dw_extract.py)
"""
import os, json, csv, math, io, re, random, gzip
import numpy as np, pandas as pd, rasterio, h3, requests
from rasterio.features import geometry_mask
from shapely.geometry import shape, Polygon, mapping
from shapely.ops import transform
from pyproj import Transformer
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, 'data'), os.path.join(HERE, 'outputs')
CHIPS = os.path.join(OUT, 'label_chips'); os.makedirs(CHIPS, exist_ok=True)
meta = json.load(open(os.path.join(DATA, 'extract_meta.json')))

# ---- Deepti's thresholds (+ the 3 values still to confirm with her, marked *) ----
EXIST_B = 0.30        # 2025 built >= 0.3 -> existing built
CROP_LOW = 0.20       # * "crop prob low" in 2025
NEW_B = 0.30          # 2026 built >= 0.3 (and 2025 < 0.3) -> new built
POSS_LO = 0.15        # 2026 built in [0.15, 0.3) -> possible new built
POSS_B25 = 0.15       # * possible new: 2025 built must be below this
POSS_JUMP = 0.10      # * possible new: built must rise by at least this much
MIN_OBS = 2           # pixel needs >= 2 clear observations in each year
WATER_OCC = 50        # JRC water occurrence >= 50% -> water, skipped
H3_RES = 11           # ~2,150 m2 per hex (~21 pixels)
HEX_MIN_PX = 2        # >= 2 pixels (~200 m2) of a class -> hex gets that class
SAMPLE = {'new': 100, 'possible': 100, 'existing': 50, 'none': 100}
random.seed(42)

to_wgs = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True).transform
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))

# ---------------- Step 3-4: pixel table ----------------
frames = []
for f in vfc['features']:
    p = f['properties']; name = p['village_name'].replace(' ', '_')
    arrs = {}
    for g in ('y2025', 'y2026', 'static'):
        with rasterio.open(os.path.join(DATA, '%s_%s.tif' % (name, g))) as src:
            a = src.read(); tr, crs, shp = src.transform, src.crs, (src.height, src.width)
            for i, b in enumerate(meta['bands'][g]): arrs[b] = a[i]
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    inside = ~geometry_mask([mapping(transform(to_utm, shape(f['geometry'])))], shp, tr)
    rr, cc = np.nonzero(inside)
    xs, ys = rasterio.transform.xy(tr, rr, cc)
    lon, lat = to_wgs(np.array(xs), np.array(ys))
    d = {'village': p['village_name'], 'village_code': p['village_code'],
         'lon': np.round(lon, 6), 'lat': np.round(lat, 6)}
    for b, a in arrs.items(): d[b] = np.nan_to_num(a[rr, cc], nan=0.0).astype('float32')
    frames.append(pd.DataFrame(d))
    print('%-15s %8d pixels' % (p['village_name'], len(rr)))
px = pd.concat(frames, ignore_index=True)

b25, b26, c25, c26 = px.built_2025, px.built_2026, px.crops_2025, px.crops_2026
px['d_built'] = b26 - b25; px['d_crops'] = c26 - c25; px['d_trees'] = px.trees_2026 - px.trees_2025
px['d_ndvi'] = px.ndvi_2026 - px.ndvi_2025
px['valid'] = (px.n_clear_2025 >= MIN_OBS) & (px.n_clear_2026 >= MIN_OBS) & (px.water_occ < WATER_OCC)
existing = (b25 >= EXIST_B) & (c25 < CROP_LOW)
new = (b25 < EXIST_B) & (b26 >= NEW_B) & (c26 < c25)
possible = (b25 < POSS_B25) & (b26 >= POSS_LO) & (b26 < NEW_B) & (px.d_built >= POSS_JUMP) & (c26 < c25)
px['rule_class'] = np.select([~px.valid, existing, new, possible], ['no_data', 'existing', 'new', 'possible'], 'none')
# diagnostics: what the crop check removes
px['new_failed_crop'] = ((b25 < EXIST_B) & (b26 >= NEW_B) & ~(c26 < c25) & px.valid).astype('int8')
px['h3_r11'] = [h3.latlng_to_cell(a, o, H3_RES) for a, o in zip(px.lat, px.lon)]
px['h3_r10'] = [h3.cell_to_parent(c, 10) for c in px.h3_r11]
px.to_csv(os.path.join(OUT, 'pixel_table.csv.gz'), index=False, float_format='%.4f', compression='gzip')
print('pixel table:', px.shape, px.rule_class.value_counts().to_dict())

# ---------------- Step 5: H3 hex table ----------------
cls = pd.get_dummies(px.rule_class).reindex(columns=['existing', 'new', 'possible', 'none', 'no_data'], fill_value=0)
px2 = pd.concat([px, cls.add_prefix('n_').astype(int)], axis=1)
MEANS = ['built_2025', 'built_2026', 'crops_2025', 'crops_2026', 'trees_2025', 'trees_2026', 'grass_2025',
         'grass_2026', 'bare_2025', 'bare_2026', 'shrub_and_scrub_2025', 'shrub_and_scrub_2026', 'built_freq_2025',
         'built_freq_2026', 'ndvi_2025', 'ndvi_2026', 'bsi_2025', 'bsi_2026', 'n_clear_2025', 'n_clear_2026',
         'd_built', 'd_crops', 'd_trees', 'd_ndvi', 'slope_deg', 'ob_v3', 'ob_2023', 'water_occ']
agg = {c: 'mean' for c in MEANS}
agg.update({'n_existing': 'sum', 'n_new': 'sum', 'n_possible': 'sum', 'n_none': 'sum', 'n_no_data': 'sum',
            'new_failed_crop': 'sum', 'lon': 'size'})
hx = px2.groupby(['h3_r11', 'village']).agg(agg).rename(columns={'lon': 'n_px'}).reset_index()
hx['d_built_max'] = px2.groupby(['h3_r11', 'village']).d_built.max().values
hx['built_2026_max'] = px2.groupby(['h3_r11', 'village']).built_2026.max().values
hx = hx[hx.n_px >= 5]                                    # drop slivers cut by the village edge
hx['hex_class'] = np.select([hx.n_new >= HEX_MIN_PX, hx.n_new + hx.n_possible >= HEX_MIN_PX,
                             hx.n_existing >= HEX_MIN_PX, hx.n_no_data > hx.n_px / 2],
                            ['new', 'possible', 'existing', 'no_data'], 'none')
ll = [h3.cell_to_latlng(c) for c in hx.h3_r11]
hx['lat'] = [round(a, 6) for a, _ in ll]; hx['lon'] = [round(o, 6) for _, o in ll]
hx['h3_r10'] = [h3.cell_to_parent(c, 10) for c in hx.h3_r11]
hx = hx.round(4)
hx.to_csv(os.path.join(OUT, 'hex_table_r11.csv'), index=False)

def hexpoly(c): return [[o, a] for a, o in h3.cell_to_boundary(c)] + [[h3.cell_to_boundary(c)[0][1], h3.cell_to_boundary(c)[0][0]]]
feats = [{'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [hexpoly(r.h3_r11)]},
          'properties': {'h3': r.h3_r11, 'village': r.village, 'hex_class': r.hex_class, 'n_new': int(r.n_new),
                         'n_possible': int(r.n_possible), 'd_built': r.d_built}}
         for r in hx[hx.hex_class.isin(['new', 'possible'])].itertuples()]
json.dump({'type': 'FeatureCollection', 'features': feats}, open(os.path.join(OUT, 'new_possible_hexes.geojson'), 'w'))

# village summary
vs = hx.groupby('village').agg(hexes=('h3_r11', 'size'), new_hex=('hex_class', lambda s: (s == 'new').sum()),
                               possible_hex=('hex_class', lambda s: (s == 'possible').sum()),
                               existing_hex=('hex_class', lambda s: (s == 'existing').sum()),
                               no_data_hex=('hex_class', lambda s: (s == 'no_data').sum()),
                               new_px=('n_new', 'sum'), possible_px=('n_possible', 'sum'),
                               existing_px=('n_existing', 'sum'), new_failed_crop_px=('new_failed_crop', 'sum'),
                               median_clear_2025=('n_clear_2025', 'median'), median_clear_2026=('n_clear_2026', 'median'),
                               ob_v3_mean=('ob_v3', 'mean')).reset_index()
vs['new_ha'] = (vs.new_px * 100 / 1e4).round(2); vs['possible_ha'] = (vs.possible_px * 100 / 1e4).round(2)
vs.to_csv(os.path.join(OUT, 'village_summary.csv'), index=False)
print(vs.to_string())

# ---------------- Validation checks (before labelling) ----------------
chk = []
ex = px[px.valid]
chk.append(('existing pixels that Google Open Buildings v3 also marks', (ex[ex.rule_class == 'existing'].ob_v3 > 0).mean()))
chk.append(('Open Buildings v3 pixels that DW calls existing', (ex[ex.ob_v3 > 0].rule_class == 'existing').mean()))
chk.append(('new pixels already a building in Open Buildings (2023)', ((ex[ex.rule_class == 'new'].ob_2023 > 0.5) | (ex[ex.rule_class == 'new'].ob_v3 > 0)).mean()))
chk.append(('pixels with < 2 clear obs (no_data share)', (px.rule_class == 'no_data').mean()))
for t in (0.2, 0.25, 0.3, 0.35, 0.4):
    chk.append(('new pixels if threshold = %.2f' % t, int(((ex.built_2025 < t) & (ex.built_2026 >= t) & (ex.crops_2026 < ex.crops_2025)).sum())))
with open(os.path.join(OUT, 'validation_checks.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['check', 'value'])
    for k, v in chk: w.writerow([k, round(float(v), 4)]); print('%-60s %s' % (k, round(float(v), 4)))

# ---------------- Step 6: stratified label sample + Wayback before/after chips ----------------
S = requests.Session(); S.headers['User-Agent'] = 'geo-research-client'
cfg = S.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json', timeout=60).json()
rel = sorted((re.search(r'(\d{4}-\d{2}-\d{2})', v['itemTitle']).group(1), k) for k, v in cfg.items())
BEFORE = [r for r in rel if r[0] <= '2025-03-31'][-1]; AFTER = rel[-1]
Z, N = 18, 2
font = ImageFont.load_default(size=18)

def tile_xy(lat, lon):
    n = 2 ** Z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n

def chip(rid, lat, lon, ring):
    fx, fy = tile_xy(lat, lon); x0, y0 = int(fx - N / 2 + 0.5), int(fy - N / 2 + 0.5)
    im = Image.new('RGB', (256 * N, 256 * N), (40, 40, 40))
    for dx in range(N):
        for dy in range(N):
            r = S.get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/'
                      'default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y0 + dy, x0 + dx), timeout=60)
            if r.ok and r.content[:2] in (b'\xff\xd8', b'\x89P'):
                im.paste(Image.open(io.BytesIO(r.content)).convert('RGB'), (dx * 256, dy * 256))
    pts = [((tile_xy(a, o)[0] - x0) * 256, (tile_xy(a, o)[1] - y0) * 256) for a, o in ring]
    ImageDraw.Draw(im).polygon(pts, outline=(255, 40, 40), width=3)
    return im

sample = []
for c, k in SAMPLE.items():
    pool = hx[hx.hex_class == c]
    sample += [dict(r._asdict(), stratum=c, stratum_size=len(pool)) for r in pool.sample(min(k, len(pool)), random_state=42).itertuples()]
rows = []
for i, r in enumerate(sample, 1):
    ring = h3.cell_to_boundary(r['h3_r11'])
    pan = [chip(BEFORE[1], r['lat'], r['lon'], ring), chip(AFTER[1], r['lat'], r['lon'], ring)]
    W = 256 * N; out = Image.new('RGB', (W * 2 + 8, W + 30), 'white')
    out.paste(pan[0], (0, 0)); out.paste(pan[1], (W + 8, 0))
    ImageDraw.Draw(out).text((6, W + 6), '#%03d %s | %s | before %s | after %s' % (i, r['h3_r11'], r['village'], BEFORE[0], AFTER[0]),
                             fill='black', font=font)
    name = '%03d_%s.jpg' % (i, r['h3_r11']); out.save(os.path.join(CHIPS, name), quality=85)
    rows.append({'n': i, 'h3_r11': r['h3_r11'], 'village': r['village'], 'stratum': r['stratum'],
                 'stratum_size': r['stratum_size'], 'lat': r['lat'], 'lon': r['lon'], 'n_new': r['n_new'],
                 'n_possible': r['n_possible'], 'd_built': r['d_built'], 'image': name,
                 'maps_link': 'https://www.google.com/maps/@%s,%s,19z/data=!3m1!1e3' % (r['lat'], r['lon']),
                 'label': '', 'note': ''})
    if i % 25 == 0: print('chips', i, '/', len(sample))
with open(os.path.join(OUT, 'label_sheet.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump({'wayback_before': BEFORE, 'wayback_after': AFTER}, open(os.path.join(OUT, 'wayback.json'), 'w'))
print('label sheet:', len(rows), 'hexes | Wayback before', BEFORE[0], 'after', AFTER[0])
