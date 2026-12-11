import warnings; warnings.filterwarnings('ignore')
exec(open('curve.py').read().split("# recall ceiling")[0])
f['p']=f.s>=.41
for v,d in list(f.groupby('village'))+[('TOTAL',f)]:
    tp=(d.p&d.y).sum(); fp=(d.p&~d.y).sum(); fn=(~d.p&d.y).sum(); tn=(~d.p&~d.y).sum(); print(v,tp,fp,fn,tn,round(100*tp/max(tp+fp,1)),round(100*tp/max(tp+fn,1)))
