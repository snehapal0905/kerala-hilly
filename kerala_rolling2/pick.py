"""Inland (>10 km) rolling villages near areas with new Wayback photos; rank by share of points with photo >= 2025-12-01."""
import csv, datetime, random, requests, pandas as pd
from shapely import wkt
from shapely.geometry import Point
from concurrent.futures import ThreadPoolExecutor
csv.field_size_limit(10**9)
C={'628480':'Vamanapuram','628479':'Nellanad','628490':'Manikkal','628491':'Theakada','628492':'Anad','628493':'Tholicode','628496':'Aryanad','628497':'Uzhamalackal',
'628498':'Vembayam','628499':'Aruvikkara','628501':'Perumkulam','628502':'Veeranakavu','628482':'Pangode','628485':'Palode','628525':'Vellarada','628526':'Keezharoor',
'628529':'Anavoor','628530':'Kunnathukal','628528':'Perumkadavila','627204':'Kalliad','627207':'Chengalai','627208':'Kayaralam','627195':'Kuttiyeri','627194':'Panniyoor',
'627193':'Kooveri','627197':'Chuzhali','627198':'Nediyanga','627262':'Thillenkeri','627261':'Muzhakkunnu','627253':'Payam','627260':'Manathana','627252':'Keezhur',
'627256':'Aralam','627267':'Kannavam','627251':'Chavassery','627969':'Malayattoor','627941':'Kodanad','627817':'Mannamangalam','627813':'Madakkathara',
'627450':'Edavanna','627448':'Urangattiri','627447':'Areekode','627405':'Raroth','627409':'Koodathayi','627408':'Engapuzha','627410':'Kodencheri','627415':'Puthur'}
G={}
for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv',encoding='utf-8-sig')):
    if r['VILLAGE_CODE'] in C:
        from shapely.ops import transform
        G[r['VILLAGE_CODE']]=transform(lambda a,b,z=None:(b,a),wkt.loads(r['WKT']))
print('found',len(G),'of',len(C),flush=True)
ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
cfg=ses.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
last=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in cfg.items()])[-1]
def cap(p):
    lon,lat=p
    for lyr in range(13):
        q={}
        for t in range(3):
            try: q=ses.get(f'{last[2]}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2',returnGeometry='false',f='json'),timeout=30).json(); break
            except Exception: pass
        if q.get('features'):
            d=q['features'][0]['attributes'].get('SRC_DATE2'); return datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'
    return '?'
rows=[]
for c,g in G.items():
    random.seed(int(c)); x0,y0,x1,y1=g.bounds; n=0
    while n<20:
        p=Point(random.uniform(x0,x1),random.uniform(y0,y1))
        if g.contains(p): rows.append((c,p.x,p.y)); n+=1
P=pd.DataFrame(rows,columns=['code','lon','lat'])
with ThreadPoolExecutor(32) as ex: P['photo']=list(ex.map(cap,zip(P.lon,P.lat)))
V=P.groupby('code').agg(new=('photo',lambda s:(s>='2025-12-01').sum()),newest=('photo','max')); V['name']=V.index.map(C)
V=V.sort_values('new',ascending=False); V.to_csv('pick.csv'); print(V.to_string())
