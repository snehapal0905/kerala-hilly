import warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd
W='C:/Users/Sneha/Downloads/wayanad_final/'
F=pd.read_csv('decmar_feats2.csv'); M=joblib.load(W+'final_model_v3/models.joblib'); RF=joblib.load(W+'final_model_v3/rf5.joblib')
TSF,FE,F5,med=M['TSF'],M['F21'],M['F5'],pd.Series(M['med'])
def test(d):
    C=pd.read_csv(W+d+'/outputs/cands.csv').merge(pd.read_csv(W+d+'/outputs/ts_features.csv').rename(columns={'key':'id'}),on='id',how='left')
    return C.merge(F[F.ds==d].drop(columns=['feb_chk','ds']),on='id')
def score(C):
    T=C[TSF].fillna(med).values; r=np.mean([m.predict_proba(C[F5].fillna(0).values)[:,1] for m in RF],0)
    return (np.sqrt(r*M['ts'].predict_proba(T)[:,1])+M['e33'].predict_proba(np.c_[C[FE].fillna(0).values,T])[:,1])/2
B=test('v4/best5'); B['lab']=open(W+'v4/best5/outputs/seq.txt').read().split(); B['y']=B.lab.isin(['N','C']); B=B[B.lab!='U']; B['s']=score(B); B['set']='mine'
R=test('v4/fresh5').merge(pd.read_csv(W+'v4/fresh5/outputs/labels_final.csv')[['id','final']],on='id'); R=R[R.final!='UNSURE']
R['y']=R.final.isin(['NEW','CLEARED','EXTENSION']); R['s']=score(R); R['set']='checked'
A=pd.concat([B,R]); A[['id','village','set','y','s']].to_csv('rolling10_scores.csv',index=False)
for t in [.41,.30]:
    print('THR',t)
    for v,d in list(A.groupby('village'))+[('TOTAL',A)]:
        p=d.s>=t; tp=(p&d.y).sum(); fp=(p&~d.y).sum(); fn=(~p&d.y).sum(); tn=(~p&~d.y).sum()
        print(f'{v}|{tp}|{tn}|{fp}|{fn}|{round(100*tp/max(tp+fp,1))}|{round(100*tp/max(tp+fn,1))}')
