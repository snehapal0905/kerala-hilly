import json, datetime, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
X=pd.read_csv('lab/sample.csv'); VC=X.groupby('village')[['lon','lat']].median()
C=json.load(open('../v4/thr5/unsure/wbconfig.json'))
REL=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in C.items() if v['itemTitle'][-11:-1]>='2025-06-01'])
ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
def cap(a):
    url,lon,lat=a
    for lyr in range(0,13):
        try:
            q=ses.get(f'{url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2,SRC_RES',returnGeometry='false',f='json'),timeout=30).json()
            if q.get('features'):
                at=q['features'][0]['attributes']; d=at.get('SRC_DATE2'); return (datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'),lyr,at.get('SRC_RES')
        except Exception: pass
    return '?',None,None
# latest release only (it holds the newest photo for each place)
last=REL[-1]
with ThreadPoolExecutor(32) as ex: R=list(ex.map(cap,[(last[2],r.lon,r.lat) for r in VC.itertuples()]))
VC['latest_photo'],VC['lyr'],VC['res']=zip(*R); VC.to_csv('lab/latest_photo.csv')
print('latest release',last[0]); print(VC.latest_photo.str[:7].value_counts().sort_index().to_string())
