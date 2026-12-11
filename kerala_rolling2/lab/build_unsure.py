import os, json, re, pandas as pd
X=pd.read_csv('lab/labels60.csv')
hl=pd.read_csv('hilly_list.csv'); dist={f"{r.village_name}-{r.village_code}":r.district for r in hl.itertuples()}
S=X[X.label=='U'].reset_index(drop=True)
G={f['properties']['id']:f['geometry'] for f in json.load(open('outputs/cands.geojson'))['features']}
print('missing',sum(i not in G for i in S.id))
CF=json.load(open('../v4/thr5/unsure/wbconfig.json'))
U=[dict(id=r.id,village=r.village,district=dist.get(r.village,''),lat=round(r.lat,5),lon=round(r.lon,5),px=int(r.px),b=str(r.b),a=str(r.a),bd=str(r.bdate),ad=str(r.adate),g=G[r.id]) for r in S.itertuples() if r.id in G]
REL=[(d,k) for d,k,_ in sorted([(v['itemTitle'][-11:-1],k,0) for k,v in CF.items() if v['itemTitle'][-11:-1]>='2022-01-01'])]
t=open('C:/Users/Sneha/OneDrive/Desktop/New5_Review/review_fresh5.html',encoding='utf-8').read()
t=re.sub(r'const U=\[.*?\];const REL=\[.*?\];','const U='+json.dumps(U)+';const REL='+json.dumps(REL)+';',t,count=1,flags=re.S)
t=re.sub(r'<title>.*?</title>','<title>Rolling 10 villages: unsure patches to mark</title>',t)
t=re.sub(r'<header><h1>.*?</h1>',f'<header><h1>Rolling 10 villages: {len(U)} unsure patches to mark</h1>',t,flags=re.S)
t=re.sub(r'<b>Why this page:</b>.*?<br><br>','<b>Why this page:</b> these are the patches from the new 10 rolling villages where Claude could not decide. Mark what you see; your marks are added to the results and precision / recall are recomputed. If a photo is hazy, pick another Wayback date from the dropdown.<br><br>',t,flags=re.S)
t=t.replace('When all 64 are done','When done').replace("a.download='fresh5_review.csv'","a.download='unsure_rolling10.csv'")
t=t.replace('<span>Blind check: no model score or earlier label shown</span>','<span>${u.village} &nbsp;·&nbsp; ${u.district} &nbsp;·&nbsp; before ${u.bd} &nbsp;·&nbsp; after ${u.ad}</span>')
t=re.sub(r"KEY='[^']*'","KEY='unsure_rolling10_v1'",t)
os.makedirs('C:/Users/Sneha/OneDrive/Desktop/Rolling10_Unsure',exist_ok=True)
open('C:/Users/Sneha/OneDrive/Desktop/Rolling10_Unsure/unsure_rolling10.html','w',encoding='utf-8').write(t)
print(len(U), 'unsure_rolling10.csv' in t, 'unsure_rolling10_v1' in t)
