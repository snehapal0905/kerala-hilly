"""Fresh Wayback check: newest photo date at up to 20 spread-out candidate patches per village."""
import datetime, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
C=ses.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
REL=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in C.items()])
last=REL[-1]; print('latest release',last[0],last[1],flush=True)
X=pd.read_csv('outputs/cands.csv',usecols=['id','village','lon','lat'])
P=X.groupby('village',group_keys=False).apply(lambda d:d.sort_values(['lat','lon']).iloc[::max(1,len(d)//20)].head(20))
def cap(a):
    lon,lat=a
    for lyr in range(0,13):
        for t in range(3):
            try:
                q=ses.get(f'{last[2]}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2',returnGeometry='false',f='json'),timeout=30).json()
                break
            except Exception: q={}
        if q.get('features'):
            d=q['features'][0]['attributes'].get('SRC_DATE2'); return datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'
    return '?'
with ThreadPoolExecutor(32) as ex: P['photo']=list(ex.map(cap,zip(P.lon,P.lat)))
P.to_csv('lab/recheck_points.csv',index=False)
V=P.groupby('village').agg(points=('id','size'),newest=('photo','max'),n_dec25=('photo',lambda s:(s>='2025-12-01').sum()),n_oct25=('photo',lambda s:(s>='2025-10-01').sum()))
V.to_csv('lab/recheck_villages.csv'); print('villages',len(V)); print(V[V.n_oct25>0].sort_values('newest',ascending=False).to_string())
