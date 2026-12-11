"""Desktop/Hilly_Change_Check/logistic.html: same photos and same saved marks, comparing Logistic SIMPLE (6 features) vs RF5 now.
'rf21' slot in the template carries the logistic score. A tab shows the weights and the full comparison across thresholds."""
import os, re, json, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report'); OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Hilly_Change_Check')
idx = open(os.path.join(OUT, 'index.html'), encoding='utf8').read()
m = re.search(r'const PTS=(\[.*?\]);const VIL=(\[.*?\]);', idx, re.S); PTS = json.loads(m.group(1)); VIL = json.loads(m.group(2))
P = pd.read_csv(os.path.join(R, 'lr_hilly_preds.csv')).set_index('id')
for p in PTS: p['rf21'] = round(float(P.lr_small[p['id']]), 3)
W = pd.read_csv(os.path.join(R, 'lr_weights.csv')); E = pd.read_csv(os.path.join(R, 'lr_compare_thresholds.csv'))
F = open(os.path.join(R, 'lr_formula.txt')).read().strip().split('\n')
DESC = {'d_bright': 'Sentinel-2: change in brightness', 'ndvi1': 'Sentinel-2: greenness AFTER', 'nrise': 'Dynamic World: months (of 5) with built-up rise ≥ 0.15',
        'base': 'Dynamic World: built-up BEFORE', 'd_vh': 'Sentinel-1 radar: change in VH', 'drise': 'Dynamic World: built-up rise (minus village drift)'}
EFF = lambda w: 'more likely change' if w > 0 else 'less likely change'
wr = ''.join(f'<tr class="{"r21" if r.kept else ""}"><td><b>{r.feature}</b></td><td>{DESC.get(r.feature, "")}</td><td>{r.weight_std:+.3f}</td><td>{r.weight_raw:+.4f}</td><td>{(EFF(r.weight_std) if r.kept else "<i>removed (weight 0)</i>")}</td></tr>' for r in W.itertuples())
best = {('Logistic SIMPLE (6 features)', .7), ('RF5 now', .5), ('RF5 now', .35), ('RF5 new', .5)}
er = ''.join(f'<tr class="{"r21" if (r.Model, r.Thr) in best else ""}"><td>{r.Model}</td><td>{r.Thr}</td><td>{r.Flagged}</td><td><b>{r.TP}</b></td><td><b>{r.FP}</b></td><td><b>{r.FN}</b></td><td>{r.TN}</td><td>{r.Precision:.0%}</td><td>{r.Recall:.0%}</td></tr>' for r in E.itertuples())
TAB = ('function features(){return `<h2>Logistic SIMPLE: weights</h2>'
       '<div class="help">Started from 21 satellite features. L1 (lasso) regularisation gives a weight of exactly 0 to features that do not help, so <b>15 features were removed and 6 kept</b>. '
       'Strength chosen automatically (strongest setting within 0.01 of the best accuracy, on training villages only). Class weight balanced. '
       'Each hilly village was scored by a model that never saw it (trained on 15 villages + the other 4 hilly villages).<br><br>'
       '<b>Formula:</b> <code>' + F[1] + '</code><br><code>' + F[2] + '</code></div>'
       '<table><tr><th>Feature</th><th>Meaning</th><th>Weight (standardised, comparable)</th><th>Weight (raw units, used in formula)</th><th>Effect</th></tr>' + wr + '</table>'
       '<div class="note">Standardised weight = effect of a 1-standard-deviation change; use it to compare features. Raw weight multiplies the feature value directly. Highlighted = kept.</div>'
       '<h2>Comparison on the 5 hilly villages (Claude photo labels, 773 counted, 212 real changes)</h2>'
       '<table><tr><th>Model</th><th>Threshold</th><th>Flagged</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th></tr>' + er + '</table>'
       '<div class="note">Highlighted rows are the main ones to compare. The Results tab counts from YOUR marks; "RF5 logistic" there = Logistic SIMPLE.</div>`}\n')
t = open(os.path.join(H, 'checker_template.html'), encoding='utf8').read()
a = t.index('function features(){'); b = t.index('function help(){'); t = t[:a] + TAB + t[b:]
for x, y in (('RF-21 = new model (21 features, trained on 15 villages). RF5 = current model (5 features, trained on Test 1).',
              'Logistic = Logistic SIMPLE (6 features, weights in the "Weights & comparison" tab). RF5 = current model (5 features, trained on Test 1).'),
             ('Features (RF5 & RF-21)', 'Weights &amp; comparison'), ('RF-21', 'Logistic')):
    t = t.replace(x, y)
t = t.replace('<title>Hilly villages: check flagged changes (2025 to 2026)</title>', '<title>Hilly villages: Logistic SIMPLE vs RF5 (2025 to 2026)</title>')
t = t.replace('All 840 candidate patches in 5 hilly villages. Mark each one. The results table updates from your marks.',
              'Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode. 840 patches. Logistic SIMPLE (6 features) vs RF5 now. Your marks are shared with the other hilly pages.')
assert 'RF-21' not in t
open(os.path.join(OUT, 'logistic.html'), 'w', encoding='utf8').write(t.replace('/*DATA*/', 'const PTS=' + json.dumps(PTS) + ';const VIL=' + json.dumps(VIL) + ';')); print('saved logistic.html')
