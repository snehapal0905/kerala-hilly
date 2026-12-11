import pandas as pd
X=pd.read_csv('sample9.csv').reset_index(drop=True)
lab=''.join(l.split()[1] for l in open('seq9.txt')); X=X.iloc[:len(lab)].copy(); X['lab']=list(lab)
D=pd.read_csv('sample9_diff.csv').imgdiff.iloc[:len(lab)].values; X.loc[D<9,'lab']='U'  # same photo before/after = unverifiable
vc=X.village.value_counts(); full=[v for v in X.village.unique() if (pd.read_csv('sample9.csv').village==v).sum()==vc[v]]
X=X[X.village.isin(full)&(X.lab!='U')]; X['y']=X.lab.isin(['N','C']); X['p']=X.flag==1
rows=[]
for v,d in list(X.groupby('village'))+[('TOTAL',X)]:
    tp=(d.p&d.y).sum(); fp=(d.p&~d.y).sum(); fn=(~d.p&d.y).sum(); tn=(~d.p&~d.y).sum()
    rows.append([v,tp,fp,fn,tn,round(100*tp/max(tp+fp,1)),round(100*tp/max(tp+fn,1)),round(100*(tp+tn)/len(d))])
R=pd.DataFrame(rows,columns=['village','TP','FP','FN','TN','P','R','Acc']); R.to_csv('eval9.csv',index=False); print(R.to_string(index=False))
print('labelled',len(lab),'unsure',lab.count('U'))
