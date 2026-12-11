import warnings; warnings.filterwarnings('ignore')
exec(open('lab/retrain_test.py').read().split('res=[]')[0])
from sklearn.ensemble import RandomForestClassifier
H['v3']=H.score
res=[]
for v in H.village.unique():
    tr,te=H[H.village!=v],H[H.village==v]
    Xtr=np.c_[Xe(tr),tr.v3.values]; Xte=np.c_[Xe(te),te.v3.values]
    m=RandomForestClassifier(500,min_samples_leaf=5,max_features='sqrt',class_weight='balanced',random_state=0,n_jobs=-1).fit(Xtr,tr.y.values)
    h=m.predict_proba(Xte)[:,1]
    for name,s in [('v3',te.v3.values),('hillonly',h),('blend',(te.v3.values+h)/2)]:
        y=te.y.values==1
        for t in np.arange(.2,.71,.05):
            p=s>=t; res.append(dict(m=name,t=round(t,2),tp=(p&y).sum(),fp=(p&~y).sum(),fn=(~p&y).sum(),tn=(~p&~y).sum()))
R=pd.DataFrame(res); G=R.groupby(['m','t'])[['tp','fp','fn','tn']].sum()
G['P']=(100*G.tp/(G.tp+G.fp)).round(); G['R']=(100*G.tp/(G.tp+G.fn)).round(); print(G.to_string())
