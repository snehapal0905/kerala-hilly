import pandas as pd
s=pd.read_csv('sample60.csv')
labs=''.join(l.split()[1] for l in open('seq60.txt'))
print(len(s),len(labs))
s=pd.concat([g for _,g in s.groupby('village',sort=True)])
s['label']=list(labs)
s.to_csv('labels60.csv',index=False)
hl=pd.read_csv('../hilly_list.csv')
rows=[]
for thr in (0.41,0.30):
  for v,g in s[s.label!='U'].groupby('village'):
    y=g.label.isin(['N','C']); p=g.score>=thr
    tp=(y&p).sum();tn=(~y&~p).sum();fp=(~y&p).sum();fn=(y&~p).sum()
    rows.append(dict(thr=thr,village=v,TP=tp,TN=tn,FP=fp,FN=fn,U=(s[s.village==v].label=='U').sum()))
r=pd.DataFrame(rows)
for thr,g in r.groupby('thr'):
  t=g[['TP','TN','FP','FN','U']].sum()
  g=g.copy();g['P']=(100*g.TP/(g.TP+g.FP)).round();g['R']=(100*g.TP/(g.TP+g.FN)).round()
  print('thr',thr);print(g.to_string(index=False))
  print('TOTAL',t.to_dict(),'P',round(100*t.TP/(t.TP+t.FP)),'R',round(100*t.TP/(t.TP+t.FN)))
