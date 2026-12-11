"""Fair re-benchmark with the full hilly labels (839 = 773 Claude + 66 user decisions).
Pool = 680 labels in 14 plains/other villages + 839 hilly. Leave-one-village-out over all 19 villages:
every village is scored by a model that never saw it. Main score = hilly villages. -> report/bench2.csv, report/bench2_oof.parquet"""
import warnings; warnings.filterwarnings('ignore')
import os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score as APS, precision_recall_curve
import compare as C
A = C.A
FL = pd.read_csv(os.path.expanduser('~/Desktop/Hilly_Change_Check/data/labels_840_final.csv'))[['id', 'final']]
H = A[A.test == 'HILL'].drop(columns='y').merge(FL, on='id'); H = H[H.final != 'UNSURE'].copy(); H['y'] = H.final.isin(['NEW', 'CLEARED']).astype(int)
P = pd.concat([C.L.assign(hill=0), H.assign(hill=1)], ignore_index=True); y = P.y.values.astype(int); V = P.village.values; VS = sorted(set(V))
F5 = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
FS = {'RF5 (current 5)': F5, 'RF5 + ndvi1': F5 + ['ndvi1'], 'RF5 + ndvi1 + dtrees': F5 + ['ndvi1', 'dtrees'],
      'DW+S2 (14)': C.DW + C.S2, 'Old all 21': C.DW + C.S2 + C.S1 + C.CTX, 'Old + DW classes (29)': C.DW + C.S2 + C.S1 + C.CTX + C.DWX,
      'Old + DW cls + terrain (33)': C.DW + C.S2 + C.S1 + C.CTX + C.DWX + C.TER, 'RF5 + embedding sim (9)': F5 + C.ESIM,
      'Everything (45)': C.DW + C.S2 + C.S1 + C.CTX + C.DWX + C.TER + C.ESIM + C.EPC}
MODELS = [m for m in C.M() if m not in ('Naive Bayes', 'LDA')]
def run(fs, mn):
    X = P[FS[fs]].values.astype(float); p = np.zeros(len(P))
    for v in VS:
        te = V == v; m = C.M()[mn]; m.fit(X[~te], y[~te]); p[te] = m.predict_proba(X[te])[:, 1]
    return fs, mn, p
def rec_at(p, yy, prec=.70):
    pr, rc, th = precision_recall_curve(yy, p); ok = pr[:-1] >= prec
    return (rc[:-1][ok].max(), th[ok][rc[:-1][ok].argmax()]) if ok.any() else (0, np.nan)
if __name__ == '__main__':
    print('pool', len(P), 'positives', y.sum(), 'hilly', int(P.hill.sum()), 'hilly positives', int(y[P.hill == 1].sum()), flush=True)
    out = Parallel(n_jobs=11, verbose=5)(delayed(run)(f, m) for f in FS for m in MODELS)
    hm = (P.hill == 1).values; rows, O = [], {}
    for f, m, p in out:
        O[f'{f}|{m}'] = p; r70, t70 = rec_at(p[hm], y[hm]); r60, _ = rec_at(p[hm], y[hm], .60)
        rows.append(dict(features=f, model=m, nfeat=len(FS[f]), H_AP=APS(y[hm], p[hm]), H_R_at_P70=r70, H_thr_P70=t70, H_R_at_P60=r60,
                         plains_AP=APS(y[~hm], p[~hm]),
                         **{f'AP_{v[:4]}': APS(y[V == v], p[V == v]) for v in ('Maranalloor', 'Puthoor', 'Pilakkad', 'Velloor', 'Thirumittacode')}))
    R = pd.DataFrame(rows).sort_values('H_AP', ascending=False); R.to_csv('report/bench2.csv', index=False)
    pd.DataFrame(O).assign(id=P.id, village=V, y=y, hill=P.hill).to_parquet('report/bench2_oof.parquet')
    pd.set_option('display.width', 250); print(R.round(3).head(40).to_string(index=False))
