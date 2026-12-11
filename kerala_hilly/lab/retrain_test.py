"""Does adding hilly labels help? Leave-one-village-out over the 10 labelled hilly villages."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import ExtraTreesClassifier
W='C:/Users/Sneha/Downloads/wayanad_final/'
M=joblib.load(W+'final_model_v3/models.joblib'); rf5=joblib.load(W+'final_model_v3/rf5.joblib')
FE,TSF,med,F5=M['F21'],M['TSF'],pd.Series(M['med']),M['F5']
# base training set (same as freeze.py)
F=pd.read_csv(W+'v4/decmar/decmar_feats.csv'); DS={'T1':'v3','T2':'v3b','T3':'v3c','HILL':'v4/hill','NEW':'v4/new5'}
D=pd.read_csv(W+'v4/p70/oof2.csv'); D['ds']=D.key.str.split(':').str[0].map(DS); D=D.merge(F,on=['id','ds'],how='left')
# hilly labelled patches with features
L=pd.concat([pd.read_csv('lab/labels9.csv'),pd.read_csv('lab/labels10.csv')]); L=L[L.lab!='U'][['id','village','lab','score']]
CV=pd.concat([pd.read_csv(f'outputs/cv/{v}.csv') for v in L.village.unique()]); TS=pd.read_csv('outputs/ts_features.csv').rename(columns={'key':'id'})
H=L.merge(CV.drop(columns=['village']),on='id').merge(TS,on='id',how='left'); H['y']=H.lab.isin(['N','C']).astype(int)
print('hilly labelled',len(H),'pos',H.y.sum())
def Xe(d): return np.c_[d[FE].fillna(0).values,d[TSF].fillna(med).values]
def rs(d):
    r=np.mean([m.predict_proba(d[F5].fillna(0).values)[:,1] for m in rf5],0); t=M['ts'].predict_proba(d[TSF].fillna(med).values)[:,1]; return np.sqrt(r*t)
H['rt']=rs(H)
res=[]
for v in H.village.unique():
    tr,te=H[H.village!=v],H[H.village==v]
    for w in [0,3]:
        if w==0: e=M['e33']
        else:
            Xa=np.r_[Xe(D),Xe(tr)]; ya=np.r_[D.y.values,tr.y.values]; sw=np.r_[np.ones(len(D)),np.full(len(tr),w)]
            e=ExtraTreesClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=0,n_jobs=-1).fit(Xa,ya,sample_weight=sw)
        s=(te.rt.values+e.predict_proba(Xe(te))[:,1])/2
        for t in [.30,.41,.5]:
            p=s>=t; y=te.y.values==1
            res.append(dict(v=v,w=w,t=t,tp=(p&y).sum(),fp=(p&~y).sum(),fn=(~p&y).sum(),tn=(~p&~y).sum()))
R=pd.DataFrame(res); G=R.groupby(['w','t'])[['tp','fp','fn','tn']].sum()
G['P']=(100*G.tp/(G.tp+G.fp)).round(); G['R']=(100*G.tp/(G.tp+G.fn)).round(); print(G)
R.to_csv('lab/retrain_lovo.csv',index=False)
