import json, os, csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import shape
from shapely import wkt
from shapely.ops import transform
csv.field_size_limit(10**9)
DL = os.path.expanduser('~/Downloads'); H = os.path.join(DL, 'wayanad_final', 'dw_model')
swap = lambda x, y, z=None: (y, x)
vil = []
with open(os.path.join(DL, 'Census Village Boundary.csv'), encoding='utf-8-sig') as fh:
    for row in csv.DictReader(fh):
        if row['STATE_NAME'].upper() == 'KERALA' and row['DISTRICT_NAME'].strip().lower() == 'wayanad':
            g = wkt.loads(row['WKT']); g = transform(swap, g) if g.centroid.x < 30 else g
            vil.append(g.buffer(0))
pil = json.load(open(os.path.join(H, 'data', 'pilot_villages.geojson')))['features']
fig, ax = plt.subplots(figsize=(9, 7), dpi=130)
def draw(g, **k):
    for p in getattr(g, 'geoms', [g]):
        x, y = p.exterior.xy; ax.fill(x, y, **k)
for g in vil: draw(g, facecolor='#eeeeee', edgecolor='#999999', linewidth=0.5)
cols = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd']
for f, c in zip(pil, cols):
    g = shape(f['geometry']); draw(g, facecolor=c, alpha=0.55, edgecolor='black', linewidth=1)
    p = g.representative_point()
    off = {'Edavaka': (-0.1, 0.12), 'Purakkadi': (-0.05, 0.15), 'Sulthanbathery': (0.12, 0.12),
           'Muttil South': (-0.2, -0.04), 'Kunnathidavaka': (-0.17, -0.06)}[f['properties']['village_name']]
    ax.annotate('%s\n%.1f km²' % (f['properties']['village_name'], f['properties']['area_km2']), (p.x, p.y),
                xytext=(p.x + off[0], p.y + off[1]), ha='center', fontsize=9, weight='bold',
                arrowprops=dict(arrowstyle='-', color='black', lw=0.8),
                bbox=dict(boxstyle='round', fc='white', ec=c, lw=1.5))
ax.set_aspect(1 / 0.98); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
ax.set_title('Wayanad: 49 census villages (grey) and the 5 pilot villages (colour), total 138 km²')
plt.tight_layout(); plt.savefig(os.path.join(H, 'pilot_villages_map.png')); print('ok')
