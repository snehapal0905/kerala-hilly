"""Step 0: cut Deepti's 5 pilot villages out of Census Village Boundary.csv -> data/pilot_villages.geojson"""
import csv, json, os
from shapely import wkt
from shapely.geometry import mapping
from shapely.ops import transform
from pyproj import Transformer
csv.field_size_limit(10**9)
DL = os.path.expanduser('~/Downloads')
PILOT = ['muttil south', 'purakkadi', 'kunnathidavaka', 'sulthanbathery', 'edavaka']
to_utm = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
swap = lambda x, y, z=None: (y, x)
feats, allnames = [], []
with open(os.path.join(DL, 'Census Village Boundary.csv'), encoding='utf-8-sig') as fh:
    for row in csv.DictReader(fh):
        if row['STATE_NAME'].upper() != 'KERALA' or row['DISTRICT_NAME'].strip().lower() != 'wayanad':
            continue
        allnames.append(row['VILLAGE_NAME'])
        if row['VILLAGE_NAME'].strip().lower() not in PILOT: continue
        g = wkt.loads(row['WKT'])
        if g.centroid.x < 30: g = transform(swap, g)
        g = g.buffer(0)
        feats.append({'type': 'Feature', 'geometry': mapping(g), 'properties': {
            'village_name': row['VILLAGE_NAME'], 'village_code': row['VILLAGE_CODE'],
            'sub_district': row['SUB_DISTRICT_NAME'], 'area_km2': round(transform(to_utm, g).area / 1e6, 2)}})
found = {f['properties']['village_name'].lower() for f in feats}
print('missing:', [p for p in PILOT if p not in found])
for f in feats: print(f['properties'])
json.dump({'type': 'FeatureCollection', 'features': feats}, open(os.path.join(os.path.dirname(__file__), 'data', 'pilot_villages.geojson'), 'w'))
