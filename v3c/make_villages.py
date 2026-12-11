"""Build data/villages.geojson for Test 3 from the Census boundary CSV (WKT is lat lon order -> swap)."""
import csv, json, sys, os
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9)
H = os.path.dirname(os.path.abspath(__file__))
PICK = {'627206': ('Malapattam', 'Kannur', '48925', '2025-02-24', '2026-04-06'),
        '627559': ('Veliyankode', 'Malappuram', '52304', '2025-02-10', '2026-04-05'),
        '627909': ('Karumathra', 'Thrissur', '22869', '2025-02-09', '2026-04-30'),
        '627982': ('Ezhikkara', 'Ernakulam', '22869', '2025-02-09', '2026-04-30'),
        '628139': ('Chempu', 'Kottayam', '52304', '2025-03-20', '2026-04-06')}
F = []
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in PICK:
        n, d, rid, bd, ad = PICK[r['VILLAGE_CODE']]
        g = transform(lambda a, b, z=None: (b, a), wkt.loads(r['WKT']))
        print(n, r['VILLAGE_NAME'], r['DISTRICT_NAME'], round(g.centroid.x, 3), round(g.centroid.y, 3), round(g.area * 1.2e4, 1), 'km2')
        F.append({'type': 'Feature', 'geometry': mapping(g), 'properties': dict(name=n, code=r['VILLAGE_CODE'], district=d, before_rid=rid, before_date=bd, after_rid='3692', after_date=ad)})
json.dump({'type': 'FeatureCollection', 'features': F}, open(os.path.join(H, 'data', 'villages.geojson'), 'w'))
print(len(F))
