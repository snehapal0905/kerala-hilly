import csv, json, re, pandas as pd
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9)
H=pd.read_csv('hilly_list.csv',dtype={'village_code':str}); HC={r.village_code:r for r in H.itertuples()}
F=[]
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv',encoding='utf-8-sig')):
    c=r['VILLAGE_CODE']
    if c in HC:
        h=HC[c]; nm=h.village_name if isinstance(h.village_name,str) else 'Town'
        name=re.sub(r'[^A-Za-z0-9]+','_',nm).strip('_')+'-'+c
        g=transform(lambda a,b,z=None:(b,a),wkt.loads(r['WKT']))
        F.append({'type':'Feature','geometry':mapping(g),'properties':dict(name=name,code=c,village=nm,district=h.district,taluk=h.taluk,area_km2=h.area_km2,slope=h.median_slope_deg)})
json.dump({'type':'FeatureCollection','features':F},open('data/villages.geojson','w')); print(len(F),'of',len(H))
missing=set(HC)-{f['properties']['code'] for f in F}; print('missing',missing)
