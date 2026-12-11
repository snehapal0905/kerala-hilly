"""How far can FN come down while staying with a SIMPLE RF5-type model (random forest, 5 features)?
Test set = Thrissur-5 (168 checked patches, never used for training or tuning).
Training pools: T1 = Test 1 (234, what deployed RF5 uses); L15 = 15 villages (680); L20 = L15 + 5 hilly villages (773 Claude labels).
Thresholds are chosen on training data only (leave-one-village-out), never on Thrissur.
-> outputs/fn_rf5.csv, outputs/fn_rf5_best5.txt"""
import os, warnings, itertools; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as AP
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
A = pd.read_csv(os.path.join(H, '..', 'all.csv'), low_memory=False)
CL = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
HL = A[A.test == 'HILL'].drop(columns='y').merge(CL[['id', 'claude_label']], on='id')
HL['y'] = HL.claude_label.map(lambda l: 1 if l in ('NEW', 'CLEARED') else np.nan if l == 'UNSURE' else 0); HL = HL[HL.y.notna()]
T1 = A[(A.test == 'T1') & A.y.notna()]; L15 = A[(A.test != 'HILL') & A.y.notna()]; L20 = pd.concat([L15, HL], ignore_index=True)
TS = pd.read_csv(os.path.join(O, 'scores.csv')).merge(pd.read_csv(os.path.join(O, 'labels.csv'))[['id', 'label']], on='id')
TS = TS[TS.label != 'UNSURE'].copy(); TS['y'] = TS.label.isin(['NEW', 'CLEARED']).astype(int); yT = TS.y.values
for D in (L20, TS): D['d_ratio'] = D.d_vh - D.d_vv; D['lpx'] = np.log(D.px)
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
POOL = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright', 'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'd_ratio', 'old_in', 'old_near', 'slope']
NT = 300
def rf(X, y, F, w='balanced', seeds=3, fill=0):
    return [RandomForestClassifier(NT, min_samples_leaf=3, max_features='sqrt', class_weight=w, random_state=s, n_jobs=-1).fit(X[F].fillna(fill).values, y) for s in range(seeds)]
def sc(ms, X, F, fill=0): return np.mean([m.predict_proba(X[F].fillna(fill).values)[:, 1] for m in ms], 0)
def vil(D): return D.village if 'village' in D else D.id.str[:3]
def lovo(D, F, w='balanced', seeds=1):
    p = np.zeros(len(D)); v = vil(D).values
    for g in np.unique(v):
        tr = v != g; p[~tr] = sc(rf(D[tr], D.y.values[tr].astype(int), F, w, seeds), D[~tr], F)
    return p
def thr_for_recall(y, p, target):  # highest threshold whose recall >= target
    for t in np.arange(.9, .05, -.01):
        if ((p >= t) & (y == 1)).sum() / max(y.sum(), 1) >= target: return round(t, 2)
    return .05
rows = []
def ev(name, p, t, note=''):
    f = p >= t; tp = int((f & (yT == 1)).sum()); fp = int((f & (yT == 0)).sum()); fn = int((~f & (yT == 1)).sum()); tn = int((~f & (yT == 0)).sum())
    rows.append(dict(Model=name, Thr=t, TP=tp, FP=fp, FN=fn, TN=tn, Precision=round(tp / max(tp + fp, 1), 2), Recall=round(tp / (tp + fn), 2), AP=round(AP(yT, p), 3), Note=note))
# A. deployed RF5 (Test 1 labels) at different thresholds
pA = TS.rf5.values
for t in (.5, .4, .35, .3, .25): ev('A. RF5 deployed (Test 1 labels)', pA, t, 'threshold only')
# B. same 5 features, more training labels
pB15 = sc(rf(L15, L15.y.astype(int).values, F5), TS, F5); pB20 = sc(rf(L20, L20.y.astype(int).values, F5), TS, F5)
for t in (.5, .4, .3): ev('B1. RF5 features, 15 villages', pB15, t, 'more labels'); ev('B2. RF5 features, 20 villages', pB20, t, 'more labels + hilly')
# C. cost-sensitive: misses cost 3x
pC = sc(rf(L20, L20.y.astype(int).values, F5, w={0: 1, 1: 3 * (L20.y == 0).sum() / (L20.y == 1).sum()}), TS, F5)
for t in (.5, .4): ev('C. RF5 features, 20 villages, miss costs 3x', pC, t, 'cost-sensitive')
# D. best 5-feature set: forward selection on L20 with leave-one-village-out AP (Thrissur never used)
NT = 120  # faster trees only for the feature search
sel = []
for k in range(5):
    best = max((f for f in POOL if f not in sel), key=lambda f: AP(L20.y.astype(int), lovo(L20, sel + [f])))
    sel.append(best); print('forward step', k + 1, sel, flush=True)
NT = 300
open(os.path.join(O, 'fn_rf5_best5.txt'), 'w').write(', '.join(sel) + '\n')
pD = sc(rf(L20, L20.y.astype(int).values, sel), TS, sel)
oofD = lovo(L20, sel)
tD = thr_for_recall(L20.y.values, oofD, .60)
for t in (.5, .4, tD): ev('D. RF, best 5 features (' + ', '.join(sel) + '), 20 villages', pD, t, 'feature swap' + (' – thr for 60% recall in training' if t == tD else ''))
# E. same as D + canopy-aware threshold: lower threshold where the patch is still very green (ndvi1 > 0.6)
for hi, lo in ((.5, .35), (.5, .3), (.45, .3)):
    t = np.where(TS.ndvi1.values > .6, lo, hi)
    f = pD >= t; tp = int((f & (yT == 1)).sum()); fp = int((f & (yT == 0)).sum()); fn = int((~f & (yT == 1)).sum()); tn = int((~f & (yT == 0)).sum())
    rows.append(dict(Model='E. D + lower threshold under tree cover', Thr=f'{hi} / {lo} if NDVI>0.6', TP=tp, FP=fp, FN=fn, TN=tn, Precision=round(tp / max(tp + fp, 1), 2), Recall=round(tp / (tp + fn), 2), AP=round(AP(yT, pD), 3), Note='canopy-aware'))
ev('ref. Simple-5 logistic', TS.s5.values, .7); ev('ref. Simple-5 logistic', TS.s5.values, .5); ev('ref. RF-21', TS.rf21.values, .5)
E = pd.DataFrame(rows); E.to_csv(os.path.join(O, 'fn_rf5.csv'), index=False); pd.set_option('display.width', 250); print(E.to_string(index=False))
TS.assign(pB20=pB20, pD=pD)[['id', 'village', 'label', 'ndvi1', 'px', 'rf5', 'pB20', 'pD']].round(3).to_csv(os.path.join(O, 'fn_rf5_preds.csv'), index=False)
