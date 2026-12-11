"""Blind check sample for the 232 hilly villages: 120 flagged + 80 near-miss (score 0.25-0.41), photos live from Wayback.
-> ~/OneDrive/Desktop/Hilly232_Review/review_hilly232.html, outputs/review_sample.csv"""
import os, json, math, datetime, requests, re, pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor
S=pd.read_csv('outputs/scores_v3.csv'); H=pd.read_csv('hilly_list.csv',dtype={'village_code':str})
S['code']=S.village.str[-6:]; S=S.drop(columns=['district'],errors='ignore').merge(H[['village_code','district']].rename(columns={'village_code':'code'}),on='code')
rng=np.random.default_rng(0)
def strat(d,n):
    w=d.groupby('district').size(); k=(w/w.sum()*n).round().astype(int); out=[]
    for dist,kk in k.items(): g=d[d.district==dist]; out.append(g.sample(min(kk,len(g)),random_state=int(rng.integers(1e9))))
    return pd.concat(out)
F=strat(S[S.flag==1],120).assign(group='flagged'); N=strat(S[(S.flag==0)&(S.score>=.25)],80).assign(group='near')
X=pd.concat([F,N]).sample(frac=1,random_state=1).reset_index(drop=True)
G={f['properties']['id']:f['geometry'] for f in json.load(open('outputs/cands.geojson'))['features']}
C=json.load(open('../v4/thr5/unsure/wbconfig.json'))
REL=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in C.items() if v['itemTitle'][-11:-1]>='2024-06-01'])
ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
def cap(url,lon,lat):
    for lyr in range(0,9):
        try:
            q=ses.get(f'{url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2',returnGeometry='false',f='json'),timeout=30).json()
            if q.get('features'):
                d=q['features'][0]['attributes'].get('SRC_DATE2'); return datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'
        except Exception: pass
    return '?'
def pair(r):
    ds=[(rel,rid,cap(u,r.lon,r.lat)) for rel,rid,u in REL]
    bef=[x for x in ds if '2024-06-01'<=x[2]<='2025-03-31']; aft=[x for x in ds if x[2]>='2026-02-01']
    b=max(bef,key=lambda x:x[2]) if bef else max([x for x in ds if x[2]!='?' and x[2]<='2025-06-30'] or [(None,'48925','?')],key=lambda x:x[2])
    a=min(aft,key=lambda x:x[2]) if aft else (None,'3692','?')
    return b[1],b[2],a[1],a[2]
with ThreadPoolExecutor(16) as ex: P=list(ex.map(pair,X.itertuples()))
X[['b','bdate','a','adate']]=pd.DataFrame(P)
X.to_csv('outputs/review_sample.csv',index=False)
U=[dict(id=r.id,village=r.village,district=r.district,lat=round(r.lat,5),lon=round(r.lon,5),px=int(r.px),b=r.b,a=r.a,bd=r.bdate,ad=r.adate,g=G[r.id]) for r in X.itertuples()]
RELJ=[(d,k) for d,k,_ in sorted([(v['itemTitle'][-11:-1],k,0) for k,v in C.items() if v['itemTitle'][-11:-1]>='2022-01-01'])]
t=open('C:/Users/Sneha/OneDrive/Desktop/New5_Review/review_fresh5.html',encoding='utf-8').read()
t=re.sub(r'const U=\[.*?\];const REL=\[.*?\];','const U='+json.dumps(U)+';const REL='+json.dumps(RELJ)+';',t,count=1,flags=re.S)
assert 'const U='+json.dumps(U)[:30] in t
t=re.sub(r'<title>.*?</title>','<title>232 hilly villages: blind check of 200 patches</title>',t)
t=re.sub(r'<header><h1>.*?</h1>','<header><h1>232 hilly villages (Ensemble v3): blind check of 200 sample patches</h1>',t,flags=re.S)
t=re.sub(r'<b>Why this page:</b>.*?<br><br>','<b>Why this page:</b> the model was run on all 232 hilly villages. These 200 patches are a random sample from every district: some the model flagged, some it nearly flagged. Your answers give the real precision and recall for the hilly villages. The model score is hidden, so you judge only from the photos. Below each map the real photo date is shown; if a photo is hazy or the date is wrong, pick another Wayback date from the dropdown.<br><br>',t,flags=re.S)
t=t.replace('When all 64 are done','When all are done (or as many as you can)').replace("a.download='fresh5_review.csv'","a.download='hilly232_review.csv'")
t=t.replace('<span>Blind check: no model score or earlier label shown</span>','<span>${u.district} &nbsp;·&nbsp; before photo ${u.bd} &nbsp;·&nbsp; after photo ${u.ad}</span>')
t=re.sub(r"KEY='[^']*'","KEY='hilly232_v3'",t)
os.makedirs('C:/Users/Sneha/OneDrive/Desktop/Hilly232_Review',exist_ok=True)
open('C:/Users/Sneha/OneDrive/Desktop/Hilly232_Review/review_hilly232.html','w',encoding='utf-8').write(t)
print(X.group.value_counts().to_dict(), 'no before pair', (X.bdate>'2025-03-31').sum()+(X.bdate=='?').sum(), 'no after pair', (X.adate=='?').sum())
