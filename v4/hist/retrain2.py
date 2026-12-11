"""Retrain with the user's corrected hilly labels (labels_840_final2.csv, column final2; 9 Dec review of 164 FN/FP patches).
Second model = ExtraTrees, leave-one-village-out over 19 villages. Final score = RF5^w * TS^(1-w) (w = 0.5 is the plain geometric mean).
Small grid: feature set x min_samples_leaf x max_features x w. Fair hilly check: threshold picked on the other 4 hilly villages, FP capped at RF5@0.35 there.
Independent check: Test 2+3 (10 villages, labels unchanged, deployed RF5 never trained there). -> retrain2.csv, retrain2_best_oof.csv"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score as APS
sys.argv = [sys.argv[0]]
import eval2 as E   # reuses the data assembly (P) from eval2
H = E.H; P = E.P.copy()
F2 = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final2.csv'))[['id', 'final2']]
hmask = P.hill == 1
P = P.merge(F2, on='id', how='left')
P.loc[hmask.values, 'y'] = P.loc[hmask.values, 'final2'].isin(['NEW', 'CLEARED']).astype(int)
P = P[~(hmask.values & (P.final2 == 'UNSURE').values)].reset_index(drop=True)
y = P.y.values.astype(int); V = P.village.values; VS = sorted(set(V)); hm = (P.hill == 1).values; ind = P.test.isin(['T2', 'T3']).values
TS = [c for c in P.columns if c.startswith('ts_')]; OPF = [c for c in P.columns if c.startswith('op_')]; HF = [c for c in P.columns if c.startswith('hm_')]
FS = {'TS': TS, 'TS+HARM': TS + HF, 'TS+HARM+OPERA': TS + HF + OPF}
GRID = [(f, leaf, mf) for f in FS for leaf in (1, 3, 8) for mf in ('sqrt', 0.5)]
def run(f, leaf, mf):
    X = P[FS[f]].values.astype(float); p = np.zeros(len(P))
    for v in VS:
        te = V == v
        m = make_pipeline(SimpleImputer(strategy='median'), ExtraTreesClassifier(500, min_samples_leaf=leaf, max_features=mf, class_weight='balanced', random_state=0, n_jobs=1)).fit(X[~te], y[~te])
        p[te] = m.predict_proba(X[te])[:, 1]
    return (f, leaf, mf), p
r5 = P.rf5_dep.values
def fair_hill(s):
    d = P[hm].assign(s=s[hm]); F = np.zeros(len(d), bool); ths = []
    for v in d.village.unique():
        tr = d[d.village != v]; cap = ((tr.y == 0) & (tr.rf5_dep >= .35)).sum()
        c = np.sort(tr.s.unique()); t = min(x for x in c if ((tr.y == 0) & (tr.s >= x)).sum() <= cap); ths.append(t)
        F[(d.village == v).values] = d.s[d.village == v] >= t
    return int(((d.y == 1) & F).sum()), int(((d.y == 0) & F).sum()), float(np.mean(ths))
def at_fp(yv, s, cap):
    o = np.argsort(-s); fp = np.cumsum(1 - yv[o]); tp = np.cumsum(yv[o]); return int(tp[np.where(fp <= cap)[0].max()])
if __name__ == '__main__':
    oldts = pd.read_csv(os.path.join(os.path.dirname(H), 'ts', 'ts_oof.csv'))[['key', 'TS only (12)|ExtraTrees']].rename(columns={'TS only (12)|ExtraTrees': 'old_ts'})
    P = P.merge(oldts, on='key', how='left')
    out = Parallel(n_jobs=9)(delayed(run)(*g) for g in GRID)
    capI = int(((y[ind] == 0) & (r5[ind] >= .35)).sum()); nreal = int(y[hm].sum())
    rows = [dict(model='RF5 alone (0.35)', w=1, H_AP=APS(y[hm], r5[hm]), H_TP_FP=(int(((y == 1) & (r5 >= .35) & hm).sum()), int(((y == 0) & (r5 >= .35) & hm).sum())),
                 H_fair=fair_hill(r5)[:2], I_AP=APS(y[ind], r5[ind]), I_TP=at_fp(y[ind], r5[ind], capI))]
    g0 = np.sqrt(r5 * P.old_ts.values)
    rows.append(dict(model='geo RF5 x old TS (not retrained)', w=.5, H_AP=APS(y[hm], g0[hm]), H_TP_FP=(int(((y == 1) & (g0 >= .39) & hm).sum()), int(((y == 0) & (g0 >= .39) & hm).sum())),
                     H_fair=fair_hill(g0)[:2], I_AP=APS(y[ind], g0[ind]), I_TP=at_fp(y[ind], g0[ind], capI)))
    OOF = P[['key', 'id', 'village', 'test', 'hill', 'y', 'rf5_dep']].copy()
    for (f, leaf, mf), p in out:
        OOF[f'{f}|{leaf}|{mf}'] = p
        for w in (.3, .4, .5, .6):
            s = r5 ** w * p ** (1 - w); fh = fair_hill(s)
            rows.append(dict(model=f'retrained {f} leaf={leaf} mf={mf}', w=w, H_AP=APS(y[hm], s[hm]), H_fair=fh[:2], thr=round(fh[2], 3), I_AP=APS(y[ind], s[ind]), I_TP=at_fp(y[ind], s[ind], capI)))
    D = pd.DataFrame(rows); D['score'] = D.H_AP.rank() + D.I_AP.rank()
    print('hilly real changes (new labels):', nreal, '| independent T2+T3: RF5@0.35 FP', capI, 'TP', int(((y[ind] == 1) & (r5[ind] >= .35)).sum()))
    pd.set_option('display.width', 250); print(D.sort_values('score', ascending=False).head(15).round(3).to_string(index=False)); print(D.head(2).round(3).to_string(index=False))
    D.to_csv(os.path.join(H, 'retrain2.csv'), index=False); OOF.to_csv(os.path.join(H, 'retrain2_oof.csv'), index=False)
