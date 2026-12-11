import warnings; warnings.filterwarnings('ignore')
import os, glob, json, joblib, numpy as np, pandas as pd
PT='outputs/ts_parts'; parts=os.listdir(PT)
src=open('ts_drive.py').read(); MONTHS=eval(src[src.index('MONTHS =')+8:].split('\n')[0])
fs=[f for f in glob.glob('outputs/cv/*.csv') if os.path.getsize(f)>10]
C=pd.concat([pd.read_csv(f) for f in fs]); n=C.village.value_counts()
ready=[v for v in n.index if sum(p.startswith(v+'_') for p in parts)==((n[v]+249)//250)*len(MONTHS)]
P=pd.concat([pd.read_csv(os.path.join(PT,p)) for p in parts if p.rsplit('_',2)[0] in ready],ignore_index=True)
W=P.pivot_table(index=['key','month'],columns='region',values=['ndvi','bsi','bright','clear','vv','vh']); W.columns=[f'{a}_{b}' for a,b in W.columns]; W=W.reset_index()
for b in ('ndvi','bsi','bright','vv','vh'): W['c_'+b]=W[b+'_patch']-W[b+'_ring']
s2ok=W.clear_patch>=.6
for b in ('ndvi','bsi','bright'): W.loc[~s2ok,'c_'+b]=np.nan
W['before']=W.month<='2025-03'; W['after']=W.month>='2025-04'; W['end']=W.month>='2025-11'
code=src[src.index('rows = []'):src.index("F = pd.DataFrame(rows)")]
rows=[]; exec(code.replace('rows = []\n',''))
F=pd.DataFrame(rows).rename(columns={'key':'id'})
M=joblib.load('../final_model_v3/models.joblib'); rf5=joblib.load('../final_model_v3/rf5.joblib')
X=C[C.village.isin(ready)].merge(F,on='id',how='left'); T=X[M['TSF']].fillna(pd.Series(M['med'])).values
X['score']=(np.sqrt(np.mean([m.predict_proba(X[M['F5']].fillna(0).values)[:,1] for m in rf5],0)*M['ts'].predict_proba(T)[:,1])+M['e33'].predict_proba(np.c_[X[M['F21']].fillna(0).values,T])[:,1])/2
X['flag']=X.score>=.41; X['ha']=X.px/100
H=pd.read_csv('hilly_list.csv',dtype={'village_code':str}); X['district']=X.village.str[-6:].map(dict(zip(H.village_code,H.district)))
d=X.groupby('district').agg(villages=('village','nunique'),patches=('id','size'),flagged=('flag','sum'),flag_ha=('ha',lambda s: s[X.loc[s.index,'flag']].sum())).round(1)
print(f'villages scored {len(ready)}/231  patches {len(X)}  flagged {int(X.flag.sum())} ({100*X.flag.mean():.0f}%)  flagged area {X[X.flag].ha.sum():.1f} ha')
print(d.to_string())
X[['id','village','district','lon','lat','px','ha','score','flag']].assign(flag=X.flag.astype(int)).round(4).to_csv('outputs/scores_v3.csv',index=False)
ids=set(X.id); feat=[]
for f in fs: feat+=[g for g in json.load(open(f[:-4]+'.geojson'))['features'] if g['properties']['id'] in ids]
json.dump({'type':'FeatureCollection','features':feat},open('outputs/cands.geojson','w')); print('saved partial scores',len(X))
