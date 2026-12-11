"""Slope of Wayanad (Copernicus DEM 30 m) inside Deepti's district and villages."""
import os, csv, json, math, numpy as np, rasterio
from rasterio.merge import merge
from rasterio.features import geometry_mask
from shapely.geometry import shape, mapping
D = os.path.expanduser('~/Downloads/wayanad_final')
srcs = [rasterio.open(os.path.join(D, 'dem', f)) for f in sorted(os.listdir(os.path.join(D, 'dem'))) if f.endswith('.tif')]
dem, tr = merge(srcs); dem = dem[0].astype('float64')
lat0 = tr.f + tr.e * dem.shape[0] / 2
dx = abs(tr.a) * 111320 * math.cos(math.radians(lat0)); dy = abs(tr.e) * 110574
gy, gx = np.gradient(dem, dy, dx)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
vill = json.load(open(os.path.join(D, 'outputs', 'WAYANAD_villages_ranked.geojson'), encoding='utf-8'))['features']
from shapely.ops import unary_union
dist = unary_union([shape(f['geometry']) for f in vill])
def stats(geom):
    m = ~geometry_mask([mapping(geom)], out_shape=slope.shape, transform=tr)
    s = slope[m]
    return {'median_deg': round(float(np.median(s)), 1), 'p90_deg': round(float(np.percentile(s, 90)), 1),
            'plain_lt5_pct': round(100 * float((s < 5).mean()), 1), 'rolling_5_10_pct': round(100 * float(((s >= 5) & (s < 10)).mean()), 1),
            'hilly_ge10_pct': round(100 * float((s >= 10).mean()), 1), 'steep_gt30_pct': round(100 * float((s > 30).mean()), 1)}
print('DISTRICT', stats(dist))
rows = []
for f in vill:
    p = f['properties']; s = stats(shape(f['geometry']))
    s['terrain_by_slope'] = 'plain' if s['median_deg'] < 5 else ('hilly' if s['median_deg'] >= 10 else 'rolling')
    rows.append({'village_name': p['village_name'], 'rank': p['rank'], **s})
rows.sort(key=lambda r: -r['median_deg'])
with open(os.path.join(D, 'outputs', 'WAYANAD_village_slope.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
from collections import Counter
print(Counter(r['terrain_by_slope'] for r in rows))
for r in rows[:5] + rows[-5:]: print(r)
