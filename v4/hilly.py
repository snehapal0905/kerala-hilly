"""Rank villages with good Esri pairs by mean slope (Copernicus GLO30) -> hilly.csv"""
import csv, json, ee
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9); ee.Initialize(project='dynamic-baseline')
P = json.load(open('../vill_pairs.json'))
used = {'Pattannur','Vellanad','Perumpadappa','Parudur','Thalayazham','Kuttiadi','Kiralur','Mookkannoor','Manjapra','Kizhakkoth','Malapattam','Veliyankode','Karumathra','Ezhikkara','Chempu'}
ok = {p[3]: p for p in P if p[2] and p[2] not in used and p[4] >= '2026-03-15' and p[5][2][5:7] in ('01','02','03') and p[5][3] >= 0.9}
G = {}
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in ok: G[r['VILLAGE_CODE']] = transform(lambda a, b, z=None: (b, a), wkt.loads(r['WKT']))
dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().setDefaultProjection('EPSG:4326', None, 30)
img = ee.Terrain.slope(dem).rename('slope').addBands(dem.rename('elev'))
fc = ee.FeatureCollection([ee.Feature(ee.Geometry(mapping(g)), {'code': c}) for c, g in G.items()])
res = img.reduceRegions(fc, ee.Reducer.mean(), 30).getInfo()
rows = []
for f in res['features']:
    c = f['properties']['code']; p = ok[c]
    rows.append([p[2], p[0], c, round(f['properties']['slope'], 1), round(f['properties']['elev']), p[5][1], p[5][2], p[4], p[5][3], round(G[c].area * 1.2e4, 1)])
rows.sort(key=lambda x: -x[3])
w = csv.writer(open('hilly.csv', 'w', newline='')); w.writerow(['name','district','code','slope','elev','before_rid','before_date','after_date','cov','km2']); w.writerows(rows)
for r in rows[:20]: print(r)
