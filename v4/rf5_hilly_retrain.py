"""RF5 on the 5 hilly villages (Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode; 840 patches).
RF5 now  = deployed: 5 features, trained on Test 1 (234 labels).
RF5 new  = SAME 5 features and SAME settings, only more training labels: 15 villages (680) + the other 4 hilly villages
           (Claude labels). Leave-one-hilly-village-out: a village is never scored by a model that saw its labels.
Settings for both: 500 trees x 5 seeds, min_samples_leaf 3, max_features sqrt, class_weight balanced, missing -> 0.
-> report/rf5_hilly.csv (metrics), report/rf5_hilly_preds.csv (840 scores), report/rf5_details.txt"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as AP
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report')
A = pd.read_csv(os.path.join(H, 'all.csv'), low_memory=False)
CL = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
HC = A[A.test == 'HILL'].drop(columns='y').merge(CL[['id', 'village', 'claude_label', 'rf21', 'rf5']].rename(columns={'village': 'vname'}), on='id')
HC['y'] = HC.claude_label.map(lambda l: 1 if l in ('NEW', 'CLEARED') else np.nan if l == 'UNSURE' else 0)
T1 = A[(A.test == 'T1') & A.y.notna()]; L15 = A[(A.test != 'HILL') & A.y.notna()]
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
def fit(X, y): return [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(X[F5].fillna(0).values, y) for s in range(5)]
def sc(ms, X): return np.mean([m.predict_proba(X[F5].fillna(0).values)[:, 1] for m in ms], 0)
HC['rf5_new'] = np.nan; info = []
for v in HC.vname.unique():
    tr = pd.concat([L15[F5 + ['y']], HC[(HC.vname != v) & HC.y.notna()][F5 + ['y']]]); y = tr.y.astype(int).values
    HC.loc[HC.vname == v, 'rf5_new'] = sc(fit(tr, y), HC[HC.vname == v]); info.append((v, len(tr), int(y.sum())))
# details of both models (trained on everything they would use) for explanation
dep = fit(T1, T1.y.astype(int).values); allv = pd.concat([L15[F5 + ['y']], HC[HC.y.notna()][F5 + ['y']]]); new = fit(allv, allv.y.astype(int).values)
def cw(y): n, p = len(y), y.sum(); return n / (2 * (n - p)), n / (2 * p)
imp = lambda ms: np.mean([m.feature_importances_ for m in ms], 0)
yd, yn = T1.y.astype(int).values, allv.y.astype(int).values
txt = [f'RF5 now: trained on {len(yd)} labels ({yd.sum()} change). Class weights: no-change {cw(yd)[0]:.2f}, change {cw(yd)[1]:.2f}',
       f'RF5 new (all 20 villages): {len(yn)} labels ({yn.sum()} change). Class weights: no-change {cw(yn)[0]:.2f}, change {cw(yn)[1]:.2f}',
       'Per hilly village, training set used: ' + '; '.join(f'{v}: {n} labels ({p} change)' for v, n, p in info),
       'Feature importance (share of splits, sums to 1):'] + [f'  {f}: now {a:.3f}  new {b:.3f}' for f, a, b in zip(F5, imp(dep), imp(new))]
open(os.path.join(R, 'rf5_details.txt'), 'w').write('\n'.join(txt) + '\n'); print('\n'.join(txt))
S = HC[HC.y.notna()]; rows = []
for col, nm in (('rf5', 'RF5 now'), ('rf5_new', 'RF5 new (retrained)')):
    for vv in ['All 5 villages'] + sorted(S.vname.unique()):
        s = S if vv == 'All 5 villages' else S[S.vname == vv]; y = s.y.values.astype(int)
        for t in (.5, .7):
            f = s[col].values >= t; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
            rows.append(dict(Model=nm, Village=vv, Thr=t, TP=tp, FP=fp, FN=fn, TN=tn, Precision=f'{100 * tp / max(tp + fp, 1):.0f}%', Recall=f'{100 * tp / max(tp + fn, 1):.0f}%'))
E = pd.DataFrame(rows); E.to_csv(os.path.join(R, 'rf5_hilly.csv'), index=False); pd.set_option('display.width', 200); print(E.to_string(index=False))
print('AP now', round(AP(S.y, S.rf5), 3), 'new', round(AP(S.y, S.rf5_new), 3))
HC[['id', 'vname', 'rf5', 'rf5_new', 'rf21', 'claude_label']].rename(columns={'vname': 'village'}).round(3).to_csv(os.path.join(R, 'rf5_hilly_preds.csv'), index=False)
