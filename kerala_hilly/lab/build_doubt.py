"""Doubt page for the 9-village test: patches Claude was unsure of, plus patches where Claude's label disagrees strongly with the model.
-> Desktop/Hilly9_Doubt/doubt9.html (live Wayback photos, nothing downloaded)"""
import os, json, re, pandas as pd
X=pd.read_csv('lab/labels9.csv'); D=pd.read_csv('lab/sample9_diff.csv').imgdiff.values; X['d']=D
y=X.lab.isin(['N','C'])
A=X[(X.lab=='U')&(X.d>=9)].assign(why='Claude unsure (cloud / blurry)')
B=X[(X.lab=='O')&(X.score>=0.6)].assign(why='Model sure of change, Claude saw none')
C_=X[y&(X.score<0.25)].assign(why='Claude saw change, model missed it')
S=pd.concat([A,B,C_]).drop_duplicates('id').sample(frac=1,random_state=3).reset_index(drop=True)
S.to_csv('lab/doubt9.csv',index=False)
G={f['properties']['id']:f['geometry'] for f in json.load(open('outputs/cands.geojson'))['features']}
miss=[i for i in S.id if i not in G]; print('missing geom',len(miss))
CF=json.load(open('../v4/thr5/unsure/wbconfig.json'))
U=[dict(id=r.id,village=r.village,district=r.why,lat=round(r.lat,5),lon=round(r.lon,5),px=int(r.px),b=str(r.b),a=str(r.a),bd=str(r.bdate),ad=str(r.adate),g=G[r.id]) for r in S.itertuples() if r.id in G]
REL=[(d,k) for d,k,_ in sorted([(v['itemTitle'][-11:-1],k,0) for k,v in CF.items() if v['itemTitle'][-11:-1]>='2022-01-01'])]
t=open('C:/Users/Sneha/OneDrive/Desktop/New5_Review/review_fresh5.html',encoding='utf-8').read()
t=re.sub(r'const U=\[.*?\];const REL=\[.*?\];','const U='+json.dumps(U)+';const REL='+json.dumps(REL)+';',t,count=1,flags=re.S)
t=re.sub(r'<title>.*?</title>','<title>Hilly 9 villages: doubtful patches to mark</title>',t)
t=re.sub(r'<header><h1>.*?</h1>',f'<header><h1>Hilly 9 villages: {len(U)} doubtful patches to mark</h1>',t,flags=re.S)
t=re.sub(r'<b>Why this page:</b>.*?<br><br>','<b>Why this page:</b> these are the patches from the 9-village hilly test where Claude was unsure, or where Claude and the model strongly disagree. The reason is shown above each patch. Mark what you see in the photos; your marks replace Claude\'s labels and the precision / recall will be recomputed. If a photo is hazy, pick another Wayback date from the dropdown.<br><br>',t,flags=re.S)
t=t.replace('When all 64 are done','When done (or as many as you can)').replace("a.download='fresh5_review.csv'","a.download='doubt9_review.csv'")
t=t.replace('<span>Blind check: no model score or earlier label shown</span>','<span><b>${u.district}</b> &nbsp;·&nbsp; ${u.village} &nbsp;·&nbsp; before ${u.bd} &nbsp;·&nbsp; after ${u.ad}</span>')
t=re.sub(r"KEY='[^']*'","KEY='doubt9_v1'",t)
os.makedirs('C:/Users/Sneha/OneDrive/Desktop/Hilly9_Doubt',exist_ok=True)
open('C:/Users/Sneha/OneDrive/Desktop/Hilly9_Doubt/doubt9.html','w',encoding='utf-8').write(t)
print(len(U), S.why.value_counts().to_dict())
