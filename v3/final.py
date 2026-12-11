"""Compact final models, stability, NEW-only view, scores for all candidates. -> res_final.csv, res_stab.csv, scores.csv"""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models.py')).read().split('# ---- 1 rules')[0])
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
LR = lambda s: make_pipeline(StandardScaler(), LogisticRegression(penalty='l1', C=0.5, solver='liblinear', class_weight='balanced'))
RF = lambda s: RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1)
CAND = {'v3-LR3: logistic on d_bright, feb, dtrees': (['d_bright', 'feb', 'dtrees'], LR),
        'v3-RF5: forest on d_bright, feb, base, old_in, d_vv': (['d_bright', 'feb', 'base', 'old_in', 'd_vv'], RF),
        'v3-RF6: forest on d_bright, feb, drise, base, old_in, d_vv': (['d_bright', 'feb', 'drise', 'base', 'old_in', 'd_vv'], RF)}
vill = D.village.values
def oof(feats, mk, seed=0, scheme='village'):
    X = D[feats].fillna(0).values; o = np.zeros(len(D))
    if scheme == 'village': folds = [vill == v for v in np.unique(vill)]
    else:
        rng = np.random.RandomState(seed); k = rng.randint(0, 5, len(D)); folds = [k == i for i in range(5)]
    for te in folds: o[te] = mk(seed).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return o
rows, stab, O_ = [], [], {}
for name, (f, mk) in CAND.items():
    o = np.mean([oof(f, mk, s) for s in range(5)], 0); O_[name] = o; ap = average_precision_score(y, o)
    for t in (.3, .4, .5, .6, .7):
        rows.append(dict(model=name, threshold=t, PR_AUC=round(ap, 3), **cm(o >= t)))
        rows.append(dict(model=name + ' [NEW building only]', threshold=t, PR_AUC='', **cm(o >= t, (D.label == 'NEW').values.astype(int))))
    for k in (10, 20, 30):
        idx = np.argsort(-o)[:k]; m = np.zeros(len(D), bool); m[idx] = True; rows.append(dict(model=name, threshold=f'top {k}', PR_AUC=round(ap, 3), **cm(m)))
    for sch in ('village', 'random5fold'):
        for s in range(10):
            oo = oof(f, mk, s, sch)
            stab.append(dict(model=name, scheme=sch, seed=s, PR_AUC=round(average_precision_score(y, oo), 3), prec_05=cm(oo >= .5)['precision'], flag_05=cm(oo >= .5)['flagged'], rec_05=cm(oo >= .5)['recall']))
F = pd.DataFrame(rows); F.to_csv(os.path.join(O, 'res_final.csv'), index=False); print(F.to_string())
S = pd.DataFrame(stab); S.to_csv(os.path.join(O, 'res_stab.csv'), index=False)
print(S.groupby(['model', 'scheme'])[['PR_AUC', 'prec_05', 'rec_05', 'flag_05']].agg(['mean', 'min', 'max']).round(2).to_string())
# per-village at 0.5 for chosen model
ch = 'v3-RF5: forest on d_bright, feb, base, old_in, d_vv'; o = O_[ch]
pv = pd.DataFrame([dict(village=v, tested=int((vill == v).sum()), **cm((o >= .5)[vill == v], y[vill == v])) for v in np.unique(vill)]); pv.to_csv(os.path.join(O, 'res_village.csv'), index=False); print(pv)
D['oof_score'] = o.round(3); D[['id', 'oof_score']].to_csv(os.path.join(O, 'oof.csv'), index=False)
# score all candidates with model fit on all labels
C = pd.read_csv(os.path.join(O, 'cands.csv')); f = CAND[ch][0]
m = [RF(s).fit(D[f].fillna(0).values, y) for s in range(5)]
C['score'] = np.mean([mm.predict_proba(C[f].fillna(0).values)[:, 1] for mm in m], 0).round(3)
C.to_csv(os.path.join(O, 'scores.csv'), index=False)
print(C.groupby('village').score.apply(lambda s: pd.Series({'cands': len(s), '>=0.5': (s >= .5).sum(), '>=0.6': (s >= .6).sum(), '>=0.7': (s >= .7).sum()})).unstack())
