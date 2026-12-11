"""v2 step 3: back-test on 2023->2025 photo labels (Edavaka, Muttil South, Purakkadi).
Compares old rules, the lead's now_built >= 0.4 / 0.5, and a random-forest score with leave-one-village-out CV.
-> outputs/v2/backtest_rules.csv, backtest_pr.csv, model.pkl, oof_scores.csv"""
import os, sys, json, pickle, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'outputs', 'v2')
C = pd.read_csv(os.path.join(OUT, 'cand_2023_2025.csv')); L = pd.read_csv(os.path.join(OUT, 'labels_2023_2025.csv'))
D = C.merge(L[['id', 'label']], on='id'); D = D[D.label.isin(['NEW', 'CLEARED', 'NO'])].reset_index(drop=True)
D['y'] = (D.label == 'NEW').astype(int); D['y_loose'] = D.label.isin(['NEW', 'CLEARED']).astype(int)
FEATS = ['px', 'fill', 'base', 'now', 'now_max', 'rise', 'rise_max', 'mrise_min', 'mrise_n15', 'contrast', 'bfreq0', 'bfreq1', 'd_bfreq',
         'trees0', 'trees1', 'd_trees', 'bare0', 'bare1', 'crops1', 'grass1', 'shrub1', 'bright1', 'd_bright', 'red1', 'd_red',
         'ndvi1', 'd_ndvi', 'ndbi1', 'd_ndbi', 'bsi1', 'd_bsi', 'b11_1', 'b2_1', 'dvv', 'dvh', 'vv1', 'slope', 'old_frac', 'old_dens', 'dw_dens']
def score(mask, y):
    tp = int((mask & (y == 1)).sum()); fp = int((mask & (y == 0)).sum()); P = int((y == 1).sum())
    return dict(flagged=tp + fp, TP=tp, FP=fp, precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / P, 3))
rule3 = (D.base < .30) & (D.rise >= .15) & (D.mrise_n15 >= 2) & (D.d_trees < 0) & (D.px >= 4) & (D.old_frac < .1)
rules = {'All candidates (lenient)': np.ones(len(D), bool), 'Rule 3 + old-building filter': rule3,
         'Rule 3 + now_built >= 0.4': rule3 & (D.now >= .4), 'Rule 3 + now_built >= 0.5': rule3 & (D.now >= .5),
         'now_built >= 0.4 (any candidate)': D.now >= .4, 'now_built >= 0.5 (any candidate)': D.now >= .5}
R = []
for k, m in rules.items():
    for tgt in ('y', 'y_loose'): R.append(dict(rule=k, truth='NEW only' if tgt == 'y' else 'NEW + cleared site', **score(np.asarray(m), D[tgt].values)))
R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, 'backtest_rules.csv'), index=False); print(R.to_string())
# random forest, leave-one-village-out -> honest out-of-fold scores
X = D[FEATS].fillna(0).values
rf = lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=-1)
for tgt in ('y', 'y_loose'):
    oof = np.zeros(len(D))
    for v in D.village.unique():
        tr, te = D.village != v, D.village == v
        m = rf().fit(X[tr], D[tgt][tr]); oof[te.values] = m.predict_proba(X[te])[:, 1]
    D['oof_' + tgt] = oof
    p, r, t = precision_recall_curve(D[tgt], oof)
    print(tgt, 'AP %.3f' % average_precision_score(D[tgt], oof), 'base rate %.3f' % D[tgt].mean())
    rows = [dict(threshold=round(float(th), 3), precision=round(float(pp), 3), recall=round(float(rr), 3)) for pp, rr, th in zip(p[:-1], r[:-1], t)]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'backtest_pr_%s.csv' % tgt), index=False)
    for th in (.5, .6, .7, .8):
        print('  score >= %.1f' % th, score(oof >= th, D[tgt].values))
    for v in D.village.unique():
        s = D.village == v; print('   ', v, 'at 0.7:', score((oof >= .7)[s.values], D[tgt][s].values))
m = rf().fit(X, D.y); imp = pd.Series(m.feature_importances_, FEATS).sort_values(ascending=False); print(imp.head(15).round(3).to_string())
imp.to_csv(os.path.join(OUT, 'feature_importance.csv'))
pickle.dump(dict(model=m, feats=FEATS), open(os.path.join(OUT, 'model.pkl'), 'wb'))
m2 = rf().fit(X, D.y_loose); pickle.dump(dict(model=m2, feats=FEATS), open(os.path.join(OUT, 'model_loose.pkl'), 'wb'))
D[['id', 'village', 'label', 'now', 'oof_y', 'oof_y_loose']].to_csv(os.path.join(OUT, 'oof_scores.csv'), index=False)
