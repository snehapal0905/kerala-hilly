"""Desktop/Hilly_Change_Check/rf5.html: same page and same saved marks as index.html, but comparing RF5 now vs RF5 new (retrained).
In the template the 'rf21' slot now carries the RF5-new score; all labels say RF5 new."""
import os, re, json, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Hilly_Change_Check')
idx = open(os.path.join(OUT, 'index.html'), encoding='utf8').read()
m = re.search(r'const PTS=(\[.*?\]);const VIL=(\[.*?\]);', idx, re.S); PTS = json.loads(m.group(1)); VIL = json.loads(m.group(2))
N = pd.read_csv(os.path.join(H, 'report', 'rf5_hilly_preds.csv')).set_index('id').rf5_new.to_dict()
for p in PTS: p['rf21'] = round(float(N[p['id']]), 3)
D = open(os.path.join(H, 'report', 'rf5_details.txt')).read()
t = open(os.path.join(H, 'checker_template.html'), encoding='utf8').read()
# features tab -> RF5 explanation
a = t.index('function features(){'); b = t.index('function help(){')
imp = re.findall(r'  (\w+): now ([\d.]+)  new ([\d.]+)', D)
feat = {'d_bright': ('Sentinel-2', 'Change in visible brightness (new roof / bare soil = brighter)'), 'feb': ('Dynamic World', 'Rise in built-up probability in February (clearest month)'),
        'base': ('Dynamic World', 'Built-up probability BEFORE (already built = not new)'), 'old_in': ('Open Buildings', 'Share of the patch already covered by a known building'),
        'd_vv': ('Sentinel-1 radar', 'Change in radar VV (walls/roofs reflect more; works through cloud)')}
rows = ''.join(f'<tr><td><b>{f}</b></td><td>{feat[f][0]}</td><td>{feat[f][1]}</td><td>{float(x):.2f}</td><td>{float(y):.2f}</td></tr>' for f, x, y in imp)
FEAT = ('function features(){return `<h2>RF5: what changed between RF5 now and RF5 new</h2>'
        '<div class="help"><b>Only the training data changed.</b> Same 5 features, same random forest settings, no new weights added, no tuning.<br>'
        '• RF5 now: trained on Test 1 only (234 labelled patches, 51 real change).<br>'
        '• RF5 new: trained on 15 earlier villages (680 labels) + the other 4 hilly villages (Claude labels). Each hilly village is scored by a model that never saw that village (leave-one-village-out).<br>'
        '• Settings for both: 500 trees × 5 seeds averaged, min 3 patches per leaf, √5 features tried per split, class weight "balanced", missing value → 0.</div>'
        '<h2>Features and importance</h2><table><tr><th>Feature</th><th>Source</th><th>What it measures</th><th>Importance RF5 now</th><th>Importance RF5 new</th></tr>' + rows + '</table>'
        '<div class="note">Importance = share of the forest\'s splitting power that uses that feature (sums to 1). It is not a weight you set; the forest learns it from the labels.</div>'
        '<h2>Class weights ("balanced")</h2><div class="note">Real changes are rarer than no-change, so each real-change example counts more during training. '
        + D.split('\n')[0].split('. ')[-1] + ' (RF5 now). ' + D.split('\n')[1].split('. ')[-1] + ' (RF5 new). These are set automatically from the label counts.</div>'
        '<h2>Threshold</h2><div class="note">Score = share of the 2,500 trees (500 × 5) that vote "change". Flag at 0.5 = at least half the trees say change; 0.7 = at least 70%.</div>`}\n')
t = t[:a] + FEAT + t[b:]
for x, y in (('RF-21 (21)', 'RF5 new'), ('RF-21 = new model (21 features, trained on 15 villages). RF5 = current model (5 features, trained on Test 1).',
             'RF5 new = same 5 features retrained on 19 villages (never on the village shown). RF5 = current model (trained on Test 1 only).'),
             ('Features (RF5 & RF-21)', 'RF5: what changed'), ('RF-21', 'RF5 new')):
    t = t.replace(x, y)
t = t.replace('<title>Hilly villages: check flagged changes (2025 to 2026)</title>', '<title>Hilly villages: RF5 now vs RF5 new (2025 to 2026)</title>')
t = t.replace('All 840 candidate patches in 5 hilly villages. Mark each one. The results table updates from your marks.',
              'Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode. All 840 candidate patches. RF5 now vs RF5 new (retrained). Your marks are shared with the main hilly page.')
assert 'RF-21' not in t
html = t.replace('/*DATA*/', 'const PTS=' + json.dumps(PTS) + ';const VIL=' + json.dumps(VIL) + ';')
open(os.path.join(OUT, 'rf5.html'), 'w', encoding='utf8').write(html); print('saved rf5.html', len(PTS))
