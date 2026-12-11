import warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
W='C:/Users/Sneha/Downloads/wayanad_final/'; K='C:/Users/Sneha/Downloads/karan_repo/'
F=pd.read_csv('decmar_feats2.csv'); M=joblib.load(W+'final_model_v2/models.joblib'); RF5=joblib.load(W+'final_model_v2/rf5.joblib')
TSF,F21,med=M['TSF'],M['F21'],pd.Series(M['med'])
DS={'T1':'v3','T2':'v3b','T3':'v3c','HILL':'v4/hill','NEW':'v4/new5'}
D=pd.read_csv(W+'v4/p70/oof2.csv'); D['ds']=D.key.str.split(':').str[0].map(DS)
D=D.merge(F.drop(columns='feb_chk'),on=['id','ds'],how='left'); assert D.dm_med.notna().all()
def test(d):
    C=pd.read_csv(W+d+'/outputs/cands.csv').merge(pd.read_csv(W+d+'/outputs/ts_features.csv').rename(columns={'key':'id'}),on='id',how='left')
    return C.merge(F[F.ds==d].drop(columns=['feb_chk','ds']),on='id')
B5,FR=test('v4/best5'),test('v4/fresh5')
# labels
B5['lab']=open(W+'v4/best5/outputs/seq.txt').read().split()
L=pd.read_csv(W+'v4/fresh5/outputs/labels_final.csv')[['id','final']]; FR=FR.merge(L,on='id')
U=pd.read_csv(K+'out_best5/units_labelled.csv')
et=lambda: ExtraTreesClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=0,n_jobs=-1)
T1=D[D.key.str.startswith('T1:')]
ts=M['ts']
V={'v2 (Feb only)':(['d_bright','feb','base','old_in','d_vv'],F21),
   'Dec-Mar median':(['d_bright','dm_med','base','old_in','d_vv'],[c if c!='feb' else 'dm_med' for c in F21 if c!='jfm_n']+['dm_n']),
   'Dec-Mar max':(['d_bright','dm_max','base','old_in','d_vv'],[c if c!='feb' else 'dm_max' for c in F21 if c!='jfm_n']+['dm_n']),
   'Dec-Mar mean':(['d_bright','dm_mean','base','old_in','d_vv'],[c if c!='feb' else 'dm_mean' for c in F21 if c!='jfm_n']+['dm_n']),
   'Dec-Mar mean, per-month drift':(['d_bright','dm_pm','base','old_in','d_vv'],[c if c!='feb' else 'dm_pm' for c in F21 if c!='jfm_n']+['dm_pm_n'])}
def cm(p,y): tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum());tn=int((~p&~y).sum()); return tp,fp,fn,tn
out=[]; per=[]
for name,(f5,fe) in V.items():
    rf=RF5 if name.startswith('v2') else [RandomForestClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=s,n_jobs=-1).fit(T1[f5].fillna(0).values,T1.y.values) for s in range(5)]
    e=M['e33'] if name.startswith('v2') else et().fit(np.c_[D[fe].fillna(0).values,D[TSF].fillna(med).values],D.y.values)
    def score(C):
        T=C[TSF].fillna(med).values; r=np.mean([m.predict_proba(C[f5].fillna(0).values)[:,1] for m in rf],0)
        return (np.sqrt(r*ts.predict_proba(T)[:,1])+e.predict_proba(np.c_[C[fe].fillna(0).values,T])[:,1])/2
    b=B5[['id','village','lab']].copy(); b['flag']=score(B5)>=0.41
    u=U[U.lab!='U'].merge(b[['id','flag']].rename(columns={'id':'uid'}),on='uid',how='left'); u['flag']=u.flag.fillna(False).astype(bool); u['y']=u.lab.isin(['N','C'])
    for v,g in list(u.groupby('village'))+[('TOTAL',g:=u)] if False else list(u.groupby('village'))+[('TOTAL',u)]:
        tp,fp,fn,tn=cm(g.flag,g.y); per.append(dict(model=name,village=v,TP=tp,FP=fp,FN=fn,TN=tn,P=round(100*tp/max(tp+fp,1)),R=round(100*tp/max(tp+fn,1))))
    f=FR[FR.final!='UNSURE'].copy(); f['flag']=score(f)>=0.41; f['y']=f.final.isin(['NEW','CLEARED','EXTENSION'])
    t1=cm(u.flag,u.y); t2=cm(f.flag,f.y)
    out.append(dict(model=name,best5=f'{t1}',b5_P=round(100*t1[0]/max(t1[0]+t1[1],1)),b5_R=round(100*t1[0]/(t1[0]+t1[2])),
                    fresh5=f'{t2}',fr_P=round(100*t2[0]/max(t2[0]+t2[1],1)),fr_R=round(100*t2[0]/(t2[0]+t2[2]))))
print(pd.DataFrame(out).to_string(index=False)); pd.DataFrame(per).to_csv('per_village2.csv',index=False); pd.DataFrame(out).to_csv('summary2.csv',index=False)
print('Feb missing (cloud) share: train %.0f%%, best5 %.0f%%, fresh5 %.0f%%'%(100*D.feb.isna().mean(),100*B5.feb.isna().mean(),100*FR.feb.isna().mean()))
