"""Full back-test of v2 on the 400 photo-labelled 2023->2025 patches. -> outputs/v2/fulltest_*.csv"""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from statsmodels.stats.proportion import proportion_confint
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'outputs', 'v2')
C = pd.read_csv(os.path.join(OUT, 'cand_2023_2025.csv')); L = pd.read_csv(os.path.join(OUT, 'labels_2023_2025.csv'))
D = C.merge(L[['id', 'label']], on='id'); D = D[D.label.isin(['NEW', 'CLEARED', 'NO'])].reset_index(drop=True)
D['y'] = D.label.isin(['NEW', 'CLEARED']).astype(int)
DW = ['px', 'fill', 'base', 'now', 'now_max', 'rise', 'rise_max', 'mrise_min', 'mrise_n15', 'contrast', 'bfreq0', 'bfreq1', 'd_bfreq',
      'trees0', 'trees1', 'd_trees', 'bare0', 'bare1', 'crops1', 'grass1', 'shrub1']
S2 = ['bright1', 'd_bright', 'red1', 'd_red', 'ndvi1', 'd_ndvi', 'ndbi1', 'd_ndbi', 'bsi1', 'd_bsi', 'b11_1', 'b2_1']
S1 = ['dvv', 'dvh', 'vv1']; CTX = ['slope', 'old_frac', 'old_dens', 'dw_dens']; FULL = DW + S2 + S1 + CTX
rf = lambda s: RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1)
blk = (np.floor(D.lon / 0.01).astype(int).astype(str) + '_' + np.floor(D.lat / 0.01).astype(int).astype(str))  # ~1 km blocks
def oof(feats, seed=0, scheme='village'):
    X = D[feats].fillna(0).values; o = np.zeros(len(D))
    splits = [(D.village != v, D.village == v) for v in D.village.unique()] if scheme == 'village' else \
             [(np.isin(np.arange(len(D)), a), np.isin(np.arange(len(D)), b)) for a, b in GroupKFold(5).split(X, D.y, blk)]
    for tr, te in splits:
        tr, te = np.asarray(tr), np.asarray(te); o[te] = rf(seed).fit(X[tr], D.y[tr]).predict_proba(X[te])[:, 1]
    return o
def stats(m, y=None):
    y = D.y.values if y is None else y; m = np.asarray(m); tp = int((m & (y == 1)).sum()); fp = int((m & (y == 0)).sum()); fn = int((~m & (y == 1)).sum()); tn = int((~m & (y == 0)).sum())
    lo, hi = proportion_confint(tp, tp + fp, method='wilson') if tp + fp else (0, 0)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(flagged=tp + fp, TP=tp, FP=fp, FN=fn, TN=tn, precision=round(p, 3), ci_low=round(lo, 3), ci_high=round(hi, 3), recall=round(r, 3), F1=round(2 * p * r / max(p + r, 1e-9), 3))
base = oof(FULL); D['score'] = base
# 1 threshold sweep
sw = pd.DataFrame([dict(threshold=t, **stats(base >= t)) for t in np.round(np.arange(.30, .86, .05), 2)]); sw.to_csv(os.path.join(OUT, 'fulltest_sweep.csv'), index=False)
print('SWEEP\n', sw.to_string(index=False))
# 2 per village per tier
pv = pd.DataFrame([dict(village=v, tier=n, **stats(((base >= a) & (base < b))[D.village == v], D.y[D.village == v].values))
                   for v in D.village.unique() for n, a, b in (('A >=0.7', .7, 9), ('B 0.6-0.7', .6, .7), ('A+B >=0.6', .6, 9))])
pv.to_csv(os.path.join(OUT, 'fulltest_village.csv'), index=False); print('VILLAGE\n', pv.to_string(index=False))
# 3 stability: 10 seeds, two CV schemes
st = []
for scheme in ('village', 'block'):
    for s in range(10):
        o = base if (scheme == 'village' and s == 0) else oof(FULL, s, scheme)
        st.append(dict(scheme=scheme, seed=s, AP=round(average_precision_score(D.y, o), 3), **{'prec_0.7': stats(o >= .7)['precision'], 'n_0.7': stats(o >= .7)['flagged'], 'prec_0.6': stats(o >= .6)['precision'], 'n_0.6': stats(o >= .6)['flagged']}))
st = pd.DataFrame(st); st.to_csv(os.path.join(OUT, 'fulltest_stability.csv'), index=False)
print('STABILITY\n', st.groupby('scheme')[['AP', 'prec_0.7', 'n_0.7', 'prec_0.6', 'n_0.6']].agg(['mean', 'min', 'max']).round(3).to_string())
# 4 ablation: which feature groups matter
ab = []
for name, f in (('DW only', DW), ('DW + Sentinel-2', DW + S2), ('DW + S2 + radar', DW + S2 + S1), ('Full (+ slope, old buildings)', FULL), ('Full minus radar', DW + S2 + CTX)):
    o = base if f is FULL else oof(f)
    ab.append(dict(features=name, n_feats=len(f), AP=round(average_precision_score(D.y, o), 3), **{'@0.7 ' + k: v for k, v in stats(o >= .7).items() if k in ('flagged', 'precision', 'recall')},
                   **{'@0.6 ' + k: v for k, v in stats(o >= .6).items() if k in ('flagged', 'precision', 'recall')}))
ab = pd.DataFrame(ab); ab.to_csv(os.path.join(OUT, 'fulltest_ablation.csv'), index=False); print('ABLATION\n', ab.to_string(index=False))
# 5 rules and the lead's thresholds, same 400 patches
r3 = (D.base < .30) & (D.rise >= .15) & (D.mrise_n15 >= 2) & (D.d_trees < 0) & (D.px >= 4)
ru = pd.DataFrame([dict(method=k, **stats(m)) for k, m in (('Wide net (all candidates)', np.ones(len(D), bool)), ('Rule 3', r3), ('Rule 3 + old-building filter', r3 & (D.old_frac < .1)),
     ('Rule 3 + filter + DW >= 0.4', r3 & (D.old_frac < .1) & (D.now >= .4)), ('Rule 3 + filter + DW >= 0.5', r3 & (D.old_frac < .1) & (D.now >= .5)),
     ('DW >= 0.3', D.now >= .3), ('DW >= 0.4', D.now >= .4), ('DW >= 0.5', D.now >= .5), ('v2 >= 0.6', base >= .6), ('v2 >= 0.7', base >= .7))])
ru.to_csv(os.path.join(OUT, 'fulltest_methods.csv'), index=False); print('METHODS\n', ru.to_string(index=False))
# 6 errors: false alarms and what they were
D[(base >= .6)].sort_values('score', ascending=False)[['id', 'village', 'label', 'score', 'now', 'rise', 'px']].round(2).to_csv(os.path.join(OUT, 'fulltest_flagged.csv'), index=False)
print('FALSE ALARMS >=0.6\n', D[(base >= .6) & (D.y == 0)][['id', 'village', 'score', 'now', 'rise', 'px']].round(2).to_string(index=False))
print('DW built by label\n', D.groupby('label').now.describe().round(2).to_string())
