"""5 new hilly villages (next 5 unused by slope in hilly.csv) -> data/villages.geojson"""
import csv, json, os
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9)
H = os.path.dirname(os.path.abspath(__file__))
HC = {r['code']: r for r in csv.DictReader(open(os.path.join(H, '..', 'hilly.csv')))}
PICK = {'627744': 'Puthuruthy', '627741': 'Thayyur', '628006': 'Keecherry', '628538': 'Vizhinjam', '627558': 'Vattamkulam'}
F = []
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in PICK:
        h = HC[r['VILLAGE_CODE']]
        g = transform(lambda a, b, z=None: (b, a), wkt.loads(r['WKT']))
        F.append({'type': 'Feature', 'geometry': mapping(g), 'properties': dict(name=PICK[r['VILLAGE_CODE']], code=r['VILLAGE_CODE'], district=h['district'],
                  before_rid=h['before_rid'], before_date=h['before_date'], after_rid='3692', after_date=h['after_date'])})
json.dump({'type': 'FeatureCollection', 'features': F}, open(os.path.join(H, 'data', 'villages.geojson'), 'w')); print(len(F), [f['properties']['name'] for f in F])
