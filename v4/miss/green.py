from load import *
d=load(); V=d.village.unique()
def score(x,f):
    tp=((x.y==1)&f).sum(); fp=((x.y==0)&f).sum(); fn=((x.y==1)&~f).sum(); tn=len(x)-tp-fp-fn
    return tp,fp,fn,tn
def f1(x,f):
    tp,fp,fn,tn=score(x,f); return 2*tp/(2*tp+fp+fn)
grid=np.round(np.arange(0.10,0.71,0.025),3)
out=[]
for s in ['rf5','comb']:
  for cut in [0.55]:
    # flat threshold chosen LOVO, and green-aware chosen LOVO
    flat=pd.Series(False,index=d.index); ga=pd.Series(False,index=d.index); ch=[]
    for v in V:
        tr=d[d.village!=v]; te=d.village==v
        tf=max(grid,key=lambda t:f1(tr,tr[s]>=t)); flat[te]=d.loc[te,s]>=tf
        g=tr.ndvi1>cut
        best=max(((a,b) for a in grid for b in grid),key=lambda ab:f1(tr,np.where(g,tr[s]>=ab[1],tr[s]>=ab[0])))
        ge=d.loc[te,'ndvi1']>cut
        ga[te]=np.where(ge,d.loc[te,s]>=best[1],d.loc[te,s]>=best[0]); ch.append((v,tf,best))
    for name,f in [('flat LOVO',flat),('green-aware LOVO',ga)]:
        tp,fp,fn,tn=score(d,f); out.append((s,name,tp,fp,fn,tn,round(tp/(tp+fp),2),round(tp/(tp+fn),2),round((tp+tn)/len(d),3)))
    print(s,ch)
for t in [0.35,0.40]:
  for s in ['rf5','comb']:
    tp,fp,fn,tn=score(d,d[s]>=t); out.append((s,f'fixed {t}',tp,fp,fn,tn,round(tp/(tp+fp),2),round(tp/(tp+fn),2),round((tp+tn)/len(d),3)))
print(pd.DataFrame(out,columns=['score','rule','TP','FP','FN','TN','prec','recall','acc']).to_string())
