import warnings; warnings.filterwarnings('ignore')
exec(open('exp.py').read().split("out=[]; per=[]")[0])
res={}
for name in ['v2 (Feb only)','Dec-Mar mean']:
    f5,fe=V[name]
    rf=RF5 if name.startswith('v2') else [RandomForestClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=s,n_jobs=-1).fit(T1[f5].fillna(0).values,T1.y.values) for s in range(5)]
    e=M['e33'] if name.startswith('v2') else et().fit(np.c_[D[fe].fillna(0).values,D[TSF].fillna(med).values],D.y.values)
    T=B5[TSF].fillna(med).values; r=np.mean([m.predict_proba(B5[f5].fillna(0).values)[:,1] for m in rf],0)
    res[name]=(np.sqrt(r*ts.predict_proba(T)[:,1])+e.predict_proba(np.c_[B5[fe].fillna(0).values,T])[:,1])/2
B5['s_v2']=res['v2 (Feb only)']; B5['s_dm']=res['Dec-Mar mean']; B5['idx']=range(len(B5))
N=B5[B5.village.str.startswith('Neyy')]
newfp=N[(N.s_dm>=.41)&(N.s_v2<.41)]; lost=N[(N.s_dm<.41)&(N.s_v2>=.41)]
cols=['idx','id','lab','px','feb','dm_mean','dm_n','dm_ok','d_bright','base','s_v2','s_dm']
print('NEW flags in Neyyattinkara:'); print(newfp[cols].round(3).to_string(index=False))
print('DROPPED flags:'); print(lost[cols].round(3).to_string(index=False))
print('feb missing share by village:'); print(B5.groupby('village').feb.apply(lambda s: round(100*s.isna().mean())).to_string())
print('mean dm_mean - feb (where feb present):'); print(B5.assign(d=B5.dm_mean-B5.feb).groupby('village').d.mean().round(3).to_string())
print('Neyy new-flag labels:',newfp.lab.value_counts().to_dict())
