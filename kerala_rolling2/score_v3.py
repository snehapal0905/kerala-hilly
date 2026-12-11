"""Score candidates with frozen Ensemble v3. -> outputs/scores_v3.csv, outputs/village_summary.csv"""
import warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd
M=joblib.load('../final_model_v3/models.joblib'); rf5=joblib.load('../final_model_v3/rf5.joblib')
C=pd.read_csv('outputs/cands.csv').merge(pd.read_csv('outputs/ts_features.csv').rename(columns={'key':'id'}),on='id',how='left')
T=C[M['TSF']].fillna(pd.Series(M['med'])).values
C['rf5']=np.mean([m.predict_proba(C[M['F5']].fillna(0).values)[:,1] for m in rf5],0)
C['ts']=M['ts'].predict_proba(T)[:,1]
C['et32']=M['e33'].predict_proba(np.c_[C[M['F21']].fillna(0).values,T])[:,1]
C['score']=(np.sqrt(C.rf5*C.ts)+C.et32)/2; C['flag']=(C.score>=M['thr']).astype(int); C['ha']=C.px/100
C[['id','village','lon','lat','px','ha','dm_mean','d_bright','rf5','ts','et32','score','flag']].round(4).to_csv('outputs/scores_v3.csv',index=False)
S=C.groupby('village').agg(patches=('id','size'),flagged=('flag','sum'),flag_ha=('ha',lambda x: x[C.loc[x.index,'flag']==1].sum())).reset_index()
S.round(2).to_csv('outputs/village_summary.csv',index=False); print(S.to_string()); print('TOTAL patches',len(C),'flagged',C.flag.sum(),'ha',round(C[C.flag==1].ha.sum(),1))
