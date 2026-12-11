"""All rule and model experiments on the photo-labelled 2025->2026 sample. -> outputs/res_*.csv, outputs/scores.csv"""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from sklearn.inspection import permutation_importance
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
L = pd.read_csv(os.path.join(O, 'labels.csv')); D = L[L.label != 'UNSURE'].reset_index(drop=True)
D['y'] = D.label.isin(['NEW', 'CLEARED']).astype(int); D['lpx'] = np.log(D.px)
y = D.y.values; R = D.in_random.values == 1
def cm(m, yy=y):
    m = np.asarray(m, bool); tp = int((m & (yy == 1)).sum()); fp = int((m & (yy == 0)).sum()); fn = int((~m & (yy == 1)).sum()); tn = int((~m & (yy == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    return dict(flagged=tp + fp, TP=tp, FP=fp, FN=fn, TN=tn, precision=round(p, 2), recall=round(r, 2), F1=round(2 * p * r / (p + r), 2) if p + r else 0)
# ---- 1 rules (DW only) ----
rules = {
 'R0 DW now >= 0.4 (DW only)': D.now >= .4,
 'R1 base<0.3 & now>=0.3': (D.base < .3) & (D.now >= .3),
 'R2 base<0.3 & rise>=0.15 in all 5 months': (D.base < .3) & (D.nrise >= 4.5),
 'R3 old rule (base<0.3, rise>=0.15, Feb>=0.15, 2 of Jan-Mar, trees fall, >=4 px)': (D.base < .30) & (D.drise >= .15) & (D.feb >= .15) & (D.jfm_n >= 2) & (D.dtrees < 0) & (D.px >= 4),
 'R3b R3 with Nov-Mar persistence (>=3 of 5 months)': (D.base < .30) & (D.drise >= .15) & (D.nrise >= 3) & (D.dtrees < 0) & (D.px >= 4),
 'R4 R3b + S2 bare/bright rise (d_bsi>0 or d_bright>0)': (D.base < .30) & (D.drise >= .15) & (D.nrise >= 3) & (D.dtrees < 0) & (D.px >= 4) & ((D.d_bsi > 0) | (D.d_bright > 0)),
 'R5 R4 + no old building inside (old_in<0.2)': (D.base < .30) & (D.drise >= .15) & (D.nrise >= 3) & (D.dtrees < 0) & (D.px >= 4) & ((D.d_bsi > 0) | (D.d_bright > 0)) & (D.old_in < .2),
 'All candidates (gate only)': np.ones(len(D), bool)}
rr = []
for k, m in rules.items():
    rr.append(dict(method=k, sample='all labelled', **cm(m)))
    rr.append(dict(method=k, sample='random only', **cm(np.asarray(m)[R], y[R])))
pd.DataFrame(rr).to_csv(os.path.join(O, 'res_rules.csv'), index=False); print(pd.DataFrame(rr).to_string())
# ---- 2 ML ----
FS = {
 'DW (6)': ['base', 'drise', 'nrise', 'feb', 'dtrees', 'lpx'],
 'DW + S2 (10)': ['base', 'drise', 'nrise', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_bsi', 'd_bright', 'd_ndbi'],
 'DW + S2 + S1 (12)': ['base', 'drise', 'nrise', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_bsi', 'd_bright', 'd_ndbi', 'd_vv', 'd_vh'],
 'DW + S2 + S1 + context (14)': ['base', 'drise', 'nrise', 'feb', 'dtrees', 'lpx', 'd_ndvi', 'd_bsi', 'd_bright', 'd_ndbi', 'd_vv', 'd_vh', 'old_in', 'slope'],
}
MD = {'Logistic L1': lambda s: make_pipeline(StandardScaler(), LogisticRegression(penalty='l1', C=0.5, solver='liblinear', class_weight='balanced')),
      'Random forest': lambda s: RandomForestClassifier(300, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1),
      'Gradient boosting': lambda s: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced', random_state=s)}
vill = D.village.values
def oof(feats, mk, seed=0):
    X = D[feats].fillna(0).values; o = np.zeros(len(D))
    for v in np.unique(vill):
        te = vill == v; o[te] = mk(seed).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return o
res, best = [], None
for fn, f in FS.items():
    for mn, mk in MD.items():
        o = np.mean([oof(f, mk, s) for s in range(3)], 0) if mn != 'Logistic L1' else oof(f, mk)
        ap = average_precision_score(y, o)
        for t in (.4, .5, .6, .7):
            res.append(dict(features=fn, model=mn, threshold=t, PR_AUC=round(ap, 3), **cm(o >= t)))
        if best is None or ap > best[0]: best = (ap, fn, mn, o)
R2 = pd.DataFrame(res); R2.to_csv(os.path.join(O, 'res_models.csv'), index=False)
print(R2[R2.threshold == .5].to_string())
# ---- 3 forward selection (logistic & RF), pick small set ----
ALL = FS['DW + S2 + S1 + context (14)']
for mn in ('Logistic L1', 'Random forest'):
    sel, steps = [], []
    for k in range(8):
        sc = {f: average_precision_score(y, oof(sel + [f], MD[mn])) for f in ALL if f not in sel}
        f = max(sc, key=sc.get); sel.append(f); steps.append(dict(model=mn, step=k + 1, added=f, PR_AUC=round(sc[f], 3)))
    pd.DataFrame(steps).to_csv(os.path.join(O, f'res_forward_{mn.split()[0]}.csv'), index=False); print(pd.DataFrame(steps).to_string())
# ---- 4 importance (permutation on full fit) and drop-one ablation for best set ----
ap0 = average_precision_score(y, oof(ALL, MD['Random forest']))
ab = []
for f in ALL:
    ab.append(dict(feature=f, PR_AUC_without=round(average_precision_score(y, oof([g for g in ALL if g != f], MD['Random forest'])), 3)))
ab = pd.DataFrame(ab); ab['drop'] = (ap0 - ab.PR_AUC_without).round(3); ab.sort_values('drop', ascending=False).to_csv(os.path.join(O, 'res_dropone.csv'), index=False)
X = D[ALL].fillna(0).values; m = MD['Random forest'](0).fit(X, y)
pi = permutation_importance(m, X, y, scoring='average_precision', n_repeats=20, random_state=0)
pd.DataFrame(dict(feature=ALL, importance=pi.importances_mean.round(3), rf_gini=m.feature_importances_.round(3))).sort_values('importance', ascending=False).to_csv(os.path.join(O, 'res_importance.csv'), index=False)
print(ab.sort_values('drop', ascending=False).to_string())
print('best', best[:3])
