"""Fair check: for each hilly village, pick the threshold on the OTHER 4 villages so that their FP is not above RF5@0.35's FP there; apply to the held-out village."""
from load import *
from scipy.stats import rankdata
t = pd.read_csv('../ts/ts_oof.csv'); t = t[t.hill == 1].copy(); t['id'] = t.key.str[5:]
d = load().merge(t[['id', 'DW+S2 + TS3 (17)|ExtraTrees']], on='id')
d['geo'] = np.sqrt(d.rf5 * d.ts); d['etd'] = d['DW+S2 + TS3 (17)|ExtraTrees']
S = {'RF5': 'rf5', 'RF5+TS mean': 'comb', 'RF5+TS geo mean': 'geo', 'DW+S2+TS3 ET': 'etd'}
V = d.village.unique(); out = []
for nm, s in S.items():
    F = pd.Series(False, index=d.index); ths = []
    for v in V:
        tr = d[d.village != v]; cap = ((tr.y == 0) & (tr.rf5 >= .35)).sum()
        cand = np.sort(tr[s].unique())
        t_ = min(c for c in cand if ((tr.y == 0) & (tr[s] >= c)).sum() <= cap)
        te = d.village == v; F[te] = d.loc[te, s] >= t_; ths.append(round(t_, 3))
    tp = ((d.y == 1) & F).sum(); fp = ((d.y == 0) & F).sum()
    out.append(dict(score=nm, TP=tp, FP=fp, FN=226 - tp, prec=round(tp / (tp + fp), 3), recall=round(tp / 226, 3), thresholds=ths))
    d['F_' + s] = F
print(pd.DataFrame(out).to_string())
# bootstrap: TP gain and FP change of geo vs RF5@0.35 fixed
rng = np.random.default_rng(0); g = []
for _ in range(2000):
    b = rng.integers(0, len(d), len(d)); x = d.iloc[b]
    g.append((((x.y == 1) & x.F_geo).sum() - ((x.y == 1) & (x.rf5 >= .35)).sum(), ((x.y == 0) & x.F_geo).sum() - ((x.y == 0) & (x.rf5 >= .35)).sum()))
g = np.array(g); print('geo vs RF5@0.35  dTP mean %.1f CI [%d,%d]  dFP mean %.1f CI [%d,%d]' % (g[:, 0].mean(), *np.percentile(g[:, 0], [2.5, 97.5]), g[:, 1].mean(), *np.percentile(g[:, 1], [2.5, 97.5])))
for v in V:
    x = d[d.village == v]; print(v, 'RF5 TP/FP', ((x.y == 1) & (x.rf5 >= .35)).sum(), ((x.y == 0) & (x.rf5 >= .35)).sum(), '| geo TP/FP', ((x.y == 1) & x.F_geo).sum(), ((x.y == 0) & x.F_geo).sum())
