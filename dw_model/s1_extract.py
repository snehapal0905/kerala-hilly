"""Sentinel-1 VV/VH median (dB) Jan-Mar 2025 and Jan-Mar 2026, same grid. -> data/<v>_s1.tif bands vv25,vh25,vv26,vh26 (dB*10+300 as uint16)"""
import ee, json, os, sys, requests
HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,'data'); ee.Initialize(project=sys.argv[1])
vfc=json.load(open(os.path.join(DATA,'pilot_villages.geojson')))
region=ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry'])) for f in vfc['features']]).geometry().bounds()
S1=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region).filter(ee.Filter.eq('instrumentMode','IW')).filter(ee.Filter.listContains('transmitterReceiverPolarisation','VH'))
ims=[]
for y in (2025,2026):
    c=S1.filterDate('%d-01-01'%y,'%d-04-01'%y).select(['VV','VH']); print(y,c.size().getInfo())
    ims.append(c.median().rename(['vv%d'%(y-2000),'vh%d'%(y-2000)]))
img=ee.Image.cat(ims).multiply(10).add(300).round().toUint16()
for f in vfc['features']:
    v=f['properties']['village_name'].replace(' ','_'); g=ee.Geometry(f['geometry'])
    url=img.clip(g).getDownloadURL({'region':g.bounds(),'scale':10,'crs':'EPSG:32643','format':'GEO_TIFF','filePerBand':False})
    r=requests.get(url,timeout=900); r.raise_for_status(); open(os.path.join(DATA,'%s_s1.tif'%v),'wb').write(r.content); print('saved',v)
