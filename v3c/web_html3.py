"""Insert the Test 3 section, header text and Test filter option into the website index.html."""
import os, json, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs'); W = 'C:/Users/Sneha/OneDrive/Desktop/change_check_2526/index.html'
C = pd.read_csv(os.path.join(O, 'scores.csv')); L = pd.read_csv(os.path.join(O, 'labels.csv'))
V = {x['properties']['name']: x['properties'] for x in json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']}
K = L[L.label != 'UNSURE'].copy(); K['y'] = K.label.isin(['NEW', 'CLEARED']); K['f'] = K.rf5 >= .5
rows = []
for v in K.groupby('village').y.sum().sort_values(ascending=False).index:
    k = K[K.village == v]; fl = int(k.f.sum()); tp = int((k.f & k.y).sum())
    rows.append(f"<tr><td>{v}</td><td>{V[v]['district']}</td><td>{V[v]['before_date']}</td><td>{V[v]['after_date']}</td><td class=n>{(C.village == v).sum()}</td><td class=n>{len(k)}</td><td class=n>{int(k.y.sum())}</td><td class=n>{fl}</td><td class=n>{tp}</td><td class=n>{round(100 * tp / fl) if fl else 0}%</td></tr>")
R = pd.read_csv(os.path.join(O, 'res_test3.csv')); R = R[R['sample'] == 'all checked'].set_index('method')
def tr(name, m, hl=False):
    r = R.loc[m]; return f"<tr{' class=hl' if hl else ''}><td>{name}</td>" + ''.join(f"<td class=n>{int(r[c])}</td>" for c in ('flagged', 'TP', 'FP', 'FN', 'TN')) + f"<td class=n>{round(r.prec * 100)}%</td><td class=n>{round(r.rec * 100)}%</td></tr>"
pr = lambda m: f"{round(R.loc[m].prec * 100)}% ({int(R.loc[m].TP)}/{int(R.loc[m].flagged)})"
nn, nc = (K.label == 'NEW').sum(), (K.label == 'CLEARED').sum()
sec = f'''<section class="band meth" id="test3">
<h2>Test 3: five more new villages</h2>
<p>Same model, same settings, not retrained. It was trained only on the Test 1 labels. None of these villages were used before.</p>
<div class="scroll"><table><tr><th>Village</th><th>District</th><th>Esri before</th><th>Esri after</th><th class=n>Candidates</th><th class=n>Checked</th><th class=n>Real change</th><th class=n>Flagged ≥ 0.5</th><th class=n>TP</th><th class=n>Precision</th></tr>
{chr(10).join(rows)}</table></div>
<p>{len(C)} candidate patches. I checked {len(L)} on the photos: 200 random patches plus every patch the model scored 0.5 or more or that passed Rule 3. {(L.label == 'UNSURE').sum()} were unclear, so {len(K)} were counted. {int(K.y.sum())} were real change ({nn} new buildings and {nc} plots cleared for construction). Veliyankode sites are shown as VLK- on this page, so they do not clash with Vellanad (VEL-).</p>
<div class="scroll"><table><tr><th>Method</th><th class=n>Flagged</th><th class=n>TP</th><th class=n>FP</th><th class=n>FN</th><th class=n>TN</th><th class=n>Precision</th><th class=n>Recall</th></tr>
{tr('Old Rule 3', 'Rule 3')}
{tr('Model ≥ 0.4', 'RF5>=0.4')}
{tr('Model ≥ 0.5', 'RF5>=0.5')}
{tr('Model ≥ 0.6', 'RF5>=0.6')}
{tr('Model ≥ 0.7', 'RF5>=0.7', True)}</table></div>
<h3>Test 1, Test 2 and Test 3 (all checked by me)</h3>
<div class="scroll"><table><tr><th>Method</th><th class=n>Test 1 precision</th><th class=n>Test 2 precision</th><th class=n>Test 3 precision</th></tr>
<tr><td>Model ≥ 0.7</td><td class=n>72% (13/18)</td><td class=n>73% (8/11)</td><td class=n>{pr('RF5>=0.7')}</td></tr>
<tr><td>Model ≥ 0.5</td><td class=n>50% (20/40)</td><td class=n>51% (36/70)</td><td class=n>{pr('RF5>=0.5')}</td></tr>
<tr><td>Old Rule 3</td><td class=n>43% (9/21)</td><td class=n>45% (5/11)</td><td class=n>{pr('Rule 3')}</td></tr></table></div>
<p>Precision on Test 3 is the same or better than Tests 1 and 2, so the model still holds on unseen villages. Malapattam had the most change (fast building on laterite hills) and most of the flags. Veliyankode had 4 flags and all were false alarms (coastal sand and palm canopy). Many Veliyankode before photos are blurry, so 14 sites there and elsewhere were marked unsure. Use the Test filter below to review only these villages.</p>
</section>
'''
h = open(W, encoding='utf-8').read()
edits = [('<section class="band meth" id="results">', sec + '<section class="band meth" id="results">'),
         ('<option value="2">Test 2 (new 5 villages)</option>', '<option value="2">Test 2 (new 5 villages)</option><option value="3">Test 3 (5 more villages)</option>'),
         ('<option value="">Both tests</option>', '<option value="">All tests</option>'),
         ('517 sites from 10 Kerala villages', '740 sites from 15 Kerala villages'),
         ('Test 2: 262 sites in Pattannur, Perumpadappa, Thalayazham, Vellanad, Parudur).', f'Test 2: 262 sites in Pattannur, Perumpadappa, Thalayazham, Vellanad, Parudur. Test 3: 223 sites in Malapattam, Veliyankode, Karumathra, Ezhikkara, Chempu).')]
for a, b in edits:
    assert h.count(a) == 1, a; h = h.replace(a, b)
open(W, 'w', encoding='utf-8').write(h); print('ok', len(h))
