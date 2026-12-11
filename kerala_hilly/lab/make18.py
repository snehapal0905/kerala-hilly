"""Per village 16 patches (8 flagged, 5 near 0.25-0.41, 3 low <0.25), Wayback before/after chips, one sheet per village.
-> lab/sample.csv, lab/chips/*.jpg, lab/sheets/<village>.jpg"""
import os, io, json, math, datetime, requests, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor
L='lab'; CH=L+'/chips'; SH=L+'/sheets18'; TD='../v4/hill/outputs/tiles'
for d in (CH,SH,TD): os.makedirs(d,exist_ok=True)
S=pd.read_csv('outputs/scores_v3.csv'); G={f['properties']['id']:f['geometry'] for f in json.load(open('outputs/cands.geojson'))['features']}
if False:
    out=[]
    for v,d in S.groupby('village'):
        f=d[d.flag==1]; n=d[(d.flag==0)&(d.score>=.25)]; l=d[d.score<.25]
        k=[min(8,len(f)),min(5,len(n)),min(3,len(l))]; spare=16-sum(k)
        for i,(g,kk) in enumerate(zip((f,n,l),k)):
            extra=min(spare,len(g)-kk); kk+=extra; spare-=extra
            out.append(g.sample(kk,random_state=0).assign(grp=['flag','near','low'][i]))
    X=pd.concat(out)
    C=json.load(open('../v4/thr5/unsure/wbconfig.json'))
    REL=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in C.items() if v['itemTitle'][-11:-1]>='2024-09-01'])
    ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
    def cap(url,lon,lat):
        for lyr in range(0,9):
            try:
                q=ses.get(f'{url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2',returnGeometry='false',f='json'),timeout=30).json()
                if q.get('features'):
                    d=q['features'][0]['attributes'].get('SRC_DATE2'); return datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'
            except Exception: pass
        return '?'
    def pair(lonlat):
        lon,lat=lonlat; ds=[(rid,cap(u,lon,lat)) for _,rid,u in REL]
        bef=[x for x in ds if '2024-06-01'<=x[1]<='2025-03-31']; aft=[x for x in ds if x[1]>='2026-02-01']
        b=max(bef,key=lambda x:x[1]) if bef else ('',''); a=min(aft,key=lambda x:x[1]) if aft else ('','')
        return b[0],b[1],a[0],a[1]
    VC=X.groupby('village')[['lon','lat']].median()
    with ThreadPoolExecutor(32) as ex: P=list(ex.map(pair,zip(VC.lon,VC.lat)))
    VP=pd.DataFrame(P,index=VC.index,columns=['b','bdate','a','adate'])
    X=X.merge(VP,left_on='village',right_index=True); X.to_csv(L+'/sample.csv',index=False)
X=pd.read_csv(L+'/sample18.csv',dtype={'b':str,'a':str})
print('sample',len(X),'no pair',((X.b.isna())|(X.a.isna())).sum(),flush=True)
Z=18; ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
def wxy(la,lo): n=2**Z*256; return (lo+180)/360*n,(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n
def tile(rid,x,y):
    p=os.path.join(TD,f'{rid}_{x}_{y}.jpg')
    if os.path.exists(p):
        try: return Image.open(p).convert('RGB')
        except Exception:
            try: os.remove(p)
            except Exception: pass
    for _ in range(6):
        try:
            q=ses.get(f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rid}/{Z}/{y}/{x}',timeout=30)
            if q.ok and q.content[:2] in (b'\xff\xd8',b'\x89P'):
                im=Image.open(io.BytesIO(q.content)).convert('RGB')
                try: im.save(p,quality=92)
                except Exception: pass
                return im
        except Exception: pass
    return Image.new('RGB',(256,256),(60,60,60))
def rings(g): return g['coordinates'] if g['type']=='Polygon' else [r for p in g['coordinates'] for r in p]
def chip(cid,rid,tag):
    out=f'{CH}/{cid}_{tag}.jpg'
    if os.path.exists(out) or not isinstance(rid,str) or not rid: return
    R=rings(G[cid]); lo=[p[0] for r in R for p in r]; la=[p[1] for r in R for p in r]
    cx,cy=(min(lo)+max(lo))/2,(min(la)+max(la))/2; half=max(70,(max(lo)-min(lo))*109500/2+35,(max(la)-min(la))*110600/2+35)
    x0,y0=wxy(cy+half/110600,cx-half/109500); x1,y1=wxy(cy-half/110600,cx+half/109500)
    tx0,ty0,tx1,ty1=int(x0//256),int(y0//256),int(x1//256),int(y1//256)
    m=Image.new('RGB',(256*(tx1-tx0+1),256*(ty1-ty0+1)))
    for tx in range(tx0,tx1+1):
        for ty in range(ty0,ty1+1): m.paste(tile(rid,tx,ty),((tx-tx0)*256,(ty-ty0)*256))
    d=ImageDraw.Draw(m)
    for r in R:
        pts=[(wxy(a,o)[0]-tx0*256,wxy(a,o)[1]-ty0*256) for o,a in r]; d.line(pts+[pts[0]],fill=(255,235,0),width=2)
    m.crop((int(x0-tx0*256),int(y0-ty0*256),int(x1-tx0*256),int(y1-ty0*256))).resize((300,300),Image.LANCZOS).save(out,quality=88)
jobs=[(r.id,r.b,'b') for r in X.itertuples()]+[(r.id,r.a,'a') for r in X.itertuples()]
done=0
with ThreadPoolExecutor(24) as ex:
    for _ in ex.map(lambda j: chip(*j),jobs):
        done+=1
        if done%500==0: print('chips',done,'/',len(jobs),flush=True)
fnt=ImageFont.truetype('arial.ttf',15)
k=0
for vn,dv in X.groupby('village',sort=False):
  dv=dv.reset_index(drop=True)
  for k0 in range(0,len(dv),16):
    d=dv.iloc[k0:k0+16].reset_index(drop=True); v=f's{k:03d}'; k+=1; rows=(len(d)+1)//2
    sh=Image.new('RGB',(2*610+10,rows*325+30),'white'); dr=ImageDraw.Draw(sh); dr.text((6,6),f'{v} {vn}  before {d.bdate.iloc[0]}  after {d.adate.iloc[0]}',fill='black',font=fnt)
    for j,r in d.iterrows():
        x=(j%2)*615; y=30+(j//2)*325; dr.text((x+4,y+2),f'#{k0+j}  {r.id}  after {r.adate}',fill='black',font=fnt)
        for t,dx in (('b',0),('a',305)):
            p=f'{CH}/{r.id}_{t}.jpg'; im=Image.open(p) if os.path.exists(p) else Image.new('RGB',(300,300),(200,200,200))
            sh.paste(im,(x+dx,y+20))
    sh.save(f'{SH}/{v}.jpg',quality=85)
print('SHEETS DONE',k,flush=True)
