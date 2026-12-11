import pandas as pd,numpy as np
B='C:/Users/Sneha/Downloads/wayanad_final/v4/'
def load():
    L=pd.read_csv('C:/Users/Sneha/Desktop/Hilly_Change_Check/data/labels_840_final.csv')
    c=pd.read_csv(B+'hill/outputs/cands.csv')
    t=pd.read_csv(B+'ts/ts_oof.csv'); t=t[t.hill==1].copy(); t['id']=t.key.str[5:]
    f=pd.read_csv(B+'ts/ts_features.csv'); f=f[f.key.str.startswith('HILL')].copy(); f['id']=f.key.str[5:]
    d=L[['id','rf5','final']].merge(c,on='id').merge(t[['id','TS only (12)|ExtraTrees']].rename(columns={'TS only (12)|ExtraTrees':'ts'}),on='id',how='left').merge(f.drop(columns='key'),on='id',how='left')
    d=d[d.final!='UNSURE'].copy(); d['y']=d.final.isin(['NEW','CLEARED']).astype(int)
    d['comb']=(d.rf5+d.ts)/2
    return d
