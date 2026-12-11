import warnings; warnings.filterwarnings('ignore')
exec(open('exp.py').read().split("out=[]; per=[]")[0])
f5,fe=V['Dec-Mar mean']
rf=[RandomForestClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=s,n_jobs=-1).fit(T1[f5].fillna(0).values,T1.y.values) for s in range(5)]
e=et().fit(np.c_[D[fe].fillna(0).values,D[TSF].fillna(med).values],D.y.values)
def score(C):
    T=C[TSF].fillna(med).values; r=np.mean([m.predict_proba(C[f5].fillna(0).values)[:,1] for m in rf],0)
    return (np.sqrt(r*ts.predict_proba(T)[:,1])+e.predict_proba(np.c_[C[fe].fillna(0).values,T])[:,1])/2
B5['s']=score(B5); f=FR[FR.final!='UNSURE'].copy(); f['s']=score(f); f['y']=f.final.isin(['NEW','CLEARED','EXTENSION'])
u=U[U.lab!='U'].merge(B5[['id','s','d_bright','d_ndvi','dm_mean']].rename(columns={'id':'uid'}),on='uid',how='left'); u['y']=u.lab.isin(['N','C'])
# recall ceiling: positives our candidate gate even contains
print('best5 positives inside our candidates: %d of %d (%.0f%%)'%(u[u.kind=='ours'].y.sum(),u.y.sum(),100*u[u.kind=='ours'].y.mean()/u.y.mean()*u[u.kind=='ours'].shape[0]/u.shape[0]))
for nm,X in [('best5',u),('fresh5',f)]:
    print(nm)
    for t in [.25,.30,.33,.36,.41,.45,.50]:
        for filt in [False,True]:
            p=(X.s.fillna(0)>=t)
            if filt: p&=~((X.d_bright.fillna(1)<0.015)&(X.d_ndvi.fillna(-1)>-0.03))   # built up but no brightening/greening loss
            y=X.y; tp=(p&y).sum(); fp=(p&~y).sum(); fn=(~p&y).sum()
            print('  t=%.2f filt=%d  TP %3d FP %3d FN %3d  P %2d R %2d'%(t,filt,tp,fp,fn,100*tp/max(tp+fp,1),100*tp/(tp+fn)))
