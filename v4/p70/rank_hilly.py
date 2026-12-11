"""Rank ALL villages with a usable Esri photo pair (relaxed rules) by mean slope; skip every village already used."""
import csv, json, ee
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9); ee.Initialize(project='dynamic-baseline')
P = json.load(open('../vill_pairs.json'))
used = {'Pattannur','Vellanad','Perumpadappa','Parudur','Thalayazham','Kuttiadi','Kiralur','Mookkannoor','Manjapra','Kizhakkoth','Malapattam','Veliyankode','Karumathra','Ezhikkara','Chempu',
        'Maranalloor','Puthoor','Pilakkad','Velloor','Thirumittacode-I','Thirumittacode','Arangottukara','Pallur','Thalassery','Varavoor','Vattamkulam','Puthuruthy','Keecherry','Thayyur','Vizhinjam (Part)'}
import glob
UC = set()
for f in ['../v3/data','../v3b/data','../v3c/data','hill/data','thr5/data','new5/data']:
    UC |= {x['properties'].get('code') or x['properties'].get('VILLAGE_CODE') for x in json.load(open(f + '/villages.geojson'))['features']}
print('used codes', len(UC), list(UC)[:5])
ok = {p[3]: p for p in P if p[3] not in UC and p[2] not in used and p[4] >= '2026-03-01' and p[5][2][5:7] in ('11','12','01','02','03') and p[5][3] >= 0.8}
print('pairs left', len(ok))
G = {}
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in ok: ok[r['VILLAGE_CODE']][2] = ok[r['VILLAGE_CODE']][2] or r['VILLAGE_NAME']; G[r['VILLAGE_CODE']] = transform(lambda a, b, z=None: (b, a), wkt.loads(r['WKT']))
dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().setDefaultProjection('EPSG:4326', None, 30)
img = ee.Terrain.slope(dem).rename('slope')
fc = ee.FeatureCollection([ee.Feature(ee.Geometry(mapping(g)), {'code': c}) for c, g in G.items()])
res = img.reduceRegions(fc, ee.Reducer.mean(), 30).getInfo()

rows = sorted([[ok[f['properties']['code']][2], ok[f['properties']['code']][0], f['properties']['code'], round(f['properties']['mean'], 1), ok[f['properties']['code']][5][1], ok[f['properties']['code']][5][2], ok[f['properties']['code']][4], ok[f['properties']['code']][5][3], round(G[f['properties']['code']].area * 1.2e4, 1)] for f in res['features'] if f['properties'].get('mean') is not None], key=lambda x: -x[3])
w = csv.writer(open('p70/hilly_more.csv', 'w', newline='')); w.writerow(['name', 'district', 'code', 'slope', 'before_rid', 'before_date', 'after_date', 'cov', 'km2']); w.writerows(rows)
for r in rows[:15]: print(r)
