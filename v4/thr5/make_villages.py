"""5 neighbouring hilly villages in Thrissur -> data/villages.geojson"""
import csv, json, os
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9)
H = os.path.dirname(os.path.abspath(__file__))
PICK = {'627717': 'Arangottukara', '627718': 'Pallur', '627719': 'Thalassery', '627720': 'Pilakkad', '627721': 'Varavoor'}
F = []
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in PICK:
        g = transform(lambda a, b, z=None: (b, a), wkt.loads(r['WKT']))
        F.append({'type': 'Feature', 'geometry': mapping(g), 'properties': dict(name=PICK[r['VILLAGE_CODE']], code=r['VILLAGE_CODE'], district='Thrissur',
                  before_rid='52304', before_date='2025-02-03', after_rid='3692', after_date='2026-05-05')})
json.dump({'type': 'FeatureCollection', 'features': F}, open(os.path.join(H, 'data', 'villages.geojson'), 'w')); print(len(F))
