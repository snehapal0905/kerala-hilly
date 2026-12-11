import csv, json, ee
from shapely import wkt
from shapely.ops import transform
from shapely.geometry import mapping
csv.field_size_limit(10**9); ee.Initialize(project='dynamic-baseline')
G={}; meta={}
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')):
    G[r['VILLAGE_CODE']]=transform(lambda a,b,z=None:(b,a),wkt.loads(r['WKT'])).simplify(0.0005); meta[r['VILLAGE_CODE']]=(r.get('VILLAGE_NAME'),r.get('DISTRICT_NAME') or r.get('DISTRICT'))
dem=ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().setDefaultProjection('EPSG:4326',None,30)
img=ee.Terrain.slope(dem).rename('slope')
codes=list(G); out=[]
for i in range(0,len(codes),200):
    fc=ee.FeatureCollection([ee.Feature(ee.Geometry(mapping(G[c])),{'code':c}) for c in codes[i:i+200]])
    out+=img.reduceRegions(fc,ee.Reducer.mean(),90).getInfo()['features']; print(i,flush=True)
w=csv.writer(open('kerala_slope.csv','w',newline='')); w.writerow(['code','name','district','slope','km2'])
for f in out:
    c=f['properties']['code']; w.writerow([c,*meta[c],round(f['properties'].get('mean') or 0,2),round(G[c].area*1.2e4,1)])
