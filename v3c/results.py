"""Join my labels to the sample and compute TP/FP/FN/TN for Rule 3 and RF5 thresholds. -> outputs/labels.csv, outputs/res_test3.csv"""
import os, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
S = pd.read_csv(os.path.join(O, 'sample.csv'))
lab = dict(l.split() for l in open(os.path.join(O, 'mylabels.txt')) if l.strip())
S['label'] = [lab[str(i)] for i in range(len(S))]; S.to_csv(os.path.join(O, 'labels.csv'), index=False)
L = S[S.label != 'UNSURE']; y = L.label.isin(['NEW', 'CLEARED'])
print('sample', len(S), 'unsure', (S.label == 'UNSURE').sum(), 'counted', len(L), 'real change', y.sum())
print(L.assign(y=y).groupby('village').agg(n=('y', 'size'), real=('y', 'sum'), hi5=('rf5', lambda s: (s >= .5).sum())))
rows = []
for nm, sub in (('all checked', L), ('random only', L[L.in_random == 1])):
    yy = sub.label.isin(['NEW', 'CLEARED'])
    for m, f in (('Rule 3', sub.r3 == 1), ('RF5>=0.4', sub.rf5 >= .4), ('RF5>=0.5', sub.rf5 >= .5), ('RF5>=0.6', sub.rf5 >= .6), ('RF5>=0.7', sub.rf5 >= .7),
                 ('RF5 top10', sub.rf5.rank(ascending=False, method='first') <= 10)):
        tp = int((f & yy).sum()); fp = int((f & ~yy).sum()); fn = int((~f & yy).sum()); tn = int((~f & ~yy).sum())
        rows.append(dict(method=m, sample=nm, flagged=tp + fp, TP=tp, FP=fp, FN=fn, TN=tn, prec=round(tp / max(tp + fp, 1), 2), rec=round(tp / max(tp + fn, 1), 2)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(O, 'res_test3.csv'), index=False); print(R.to_string(index=False))
