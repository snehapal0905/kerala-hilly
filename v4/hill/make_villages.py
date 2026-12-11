"""Build data/villages.geojson for Test 3 from the Census boundary CSV (WKT is lat lon order -> swap)."""
import csv, json, sys, os
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9)
H = os.path.dirname(os.path.abspath(__file__))
PICK = {'627270': ('Puthoor', 'Kannur', '48925', '2025-01-27', '2026-04-06'),
        '627720': ('Pilakkad', 'Thrissur', '52304', '2025-02-03', '2026-05-05'),
        '628527': ('Maranalloor', 'Thiruvananthapuram', '25285', '2025-02-08', '2026-05-06'),
        '628140': ('Velloor', 'Kottayam', '22869', '2025-02-07', '2026-04-06'),
        '627590': ('Thirumittacode', 'Palakkad', '22869', '2025-02-02', '2026-05-05')}
F = []
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in PICK:
        n, d, rid, bd, ad = PICK[r['VILLAGE_CODE']]
        g = transform(lambda a, b, z=None: (b, a), wkt.loads(r['WKT']))
        print(n, r['VILLAGE_NAME'], r['DISTRICT_NAME'], round(g.centroid.x, 3), round(g.centroid.y, 3), round(g.area * 1.2e4, 1), 'km2')
        F.append({'type': 'Feature', 'geometry': mapping(g), 'properties': dict(name=n, code=r['VILLAGE_CODE'], district=d, before_rid=rid, before_date=bd, after_rid='3692', after_date=ad)})
json.dump({'type': 'FeatureCollection', 'features': F}, open(os.path.join(H, 'data', 'villages.geojson'), 'w'))
print(len(F))
