"""Remaining 9 villages: keep patches whose newest Wayback photo (latest release) is >= 2025-12-01; pick before release per village."""
import datetime, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
C=ses.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
REL=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in C.items() if v['itemTitle'][-11:-1]>='2024-09-01'])
LAST=REL[-1]
def cap(url,lon,lat):
    for lyr in range(0,13):
        q={}
        for t in range(3):
            try: q=ses.get(f'{url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2',returnGeometry='false',f='json'),timeout=30).json(); break
            except Exception: pass
        if q.get('features'):
            d=q['features'][0]['attributes'].get('SRC_DATE2'); return datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'
    return '?'
CODES=['627818','627449','627192','628522','627269','627266','627406','627815','628494']
S=pd.read_csv('outputs/scores_v3.csv'); S=S[S.village.str[-6:].isin(CODES)].copy()
with ThreadPoolExecutor(32) as ex: S['adate']=list(ex.map(lambda p:cap(LAST[2],*p),zip(S.lon,S.lat)))
S=S[S.adate>='2025-12-01'].copy(); S['a']=LAST[1]; print('kept',len(S),S.groupby('village').size().to_dict(),flush=True)
def bef(p):
    ds=[(rid,cap(u,*p)) for d,rid,u in REL if d<='2025-12-31']
    b=[x for x in ds if '2024-06-01'<=x[1]<='2025-03-31']; return max(b,key=lambda x:x[1]) if b else ('','')
VC=S.groupby('village')[['lon','lat']].median()
with ThreadPoolExecutor(16) as ex: B=list(ex.map(bef,zip(VC.lon,VC.lat)))
VC['b'],VC['bdate']=zip(*B); print(VC.to_string(),flush=True)
S=S.merge(VC[['b','bdate']],left_on='village',right_index=True).sort_values(['village','id'])
S.to_csv('lab/sample18.csv',index=False); print('saved',len(S))
