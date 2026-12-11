"""Re-run of the strongest fn_rf5 options WITHOUT Pilakkad in training (Pilakkad is also a Thrissur test village).
Test: all Thrissur-5 (168) and the 4 villages never seen (Thrissur minus Pilakkad, 121). -> outputs/fn_rf5_fair.csv"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as AP
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
A = pd.read_csv(os.path.join(H, '..', 'all.csv'), low_memory=False)
CL = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
HL = A[A.test == 'HILL'].drop(columns='y').merge(CL[['id', 'claude_label', 'village']].rename(columns={'village': 'vname'}), on='id')
HL['y'] = HL.claude_label.map(lambda l: 1 if l in ('NEW', 'CLEARED') else np.nan if l == 'UNSURE' else 0)
HL = HL[HL.y.notna() & (HL.vname != 'Pilakkad')]
L15 = A[(A.test != 'HILL') & A.y.notna()]; L19 = pd.concat([L15, HL], ignore_index=True)
TS = pd.read_csv(os.path.join(O, 'scores.csv')).merge(pd.read_csv(os.path.join(O, 'labels.csv'))[['id', 'label']], on='id')
TS = TS[TS.label != 'UNSURE'].copy(); TS['y'] = TS.label.isin(['NEW', 'CLEARED']).astype(int)
for D in (L19, TS): D['lpx'] = np.log(D.px)
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']; FD = ['d_bright', 'lpx', 'bsi1', 'old_near', 'd_ndbi']
def rf(X, F, w='balanced'): return [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight=w, random_state=s, n_jobs=-1).fit(X[F].fillna(0).values, X.y.astype(int).values) for s in range(5)]
def sc(ms, F): return np.mean([m.predict_proba(TS[F].fillna(0).values)[:, 1] for m in ms], 0)
cw = {0: 1, 1: 3 * (L19.y == 0).sum() / (L19.y == 1).sum()}
P = {'RF5 deployed (Test 1 labels, 234)': TS.rf5.values,
     'RF5 same 5 features, retrained 19 villages (no Pilakkad)': sc(rf(L19, F5), F5),
     'RF5 same 5 features, 19 villages, miss costs 3x': sc(rf(L19, F5, cw), F5),
     'RF new 5 features (d_bright, lpx, bsi1, old_near, d_ndbi), 19 villages': sc(rf(L19, FD), FD)}
rows = []
for nm, p in P.items():
    for sub, m in (('all 5 villages', np.ones(len(TS), bool)), ('4 unseen villages', (TS.village != 'Pilakkad').values)):
        y = TS.y.values[m]; q = p[m]
        for t in (.5, .4, .3):
            f = q >= t; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
            rows.append(dict(Model=nm, Test=sub, Thr=t, TP=tp, FP=fp, FN=fn, TN=tn, Precision=round(tp / max(tp + fp, 1), 2), Recall=round(tp / (tp + fn), 2), AP=round(AP(y, q), 3)))
E = pd.DataFrame(rows); E.to_csv(os.path.join(O, 'fn_rf5_fair.csv'), index=False); pd.set_option('display.width', 250); print(E.to_string(index=False))
TS.assign(**{f'p{i}': v for i, v in enumerate(P.values())})[['id', 'village', 'label', 'rf5', 'p1', 'p2', 'p3']].round(3).to_csv(os.path.join(O, 'fn_rf5_fair_preds.csv'), index=False)
