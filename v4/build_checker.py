"""Builds Desktop/Hilly_Change_Check: a local web page to mark every flagged hilly patch (before/after Wayback) and see the results table from your own marks.
Also copies the reports, data and scripts into the same folder."""
import os, json, shutil
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Hilly_Change_Check')
for d in ('images', 'reports', 'data', 'scripts'): os.makedirs(os.path.join(OUT, d), exist_ok=True)
F = pd.read_csv(os.path.join(H, 'report/all_flags.csv')); P = pd.read_csv(os.path.join(H, 'report/hill_preds.csv'))
VP = {f['properties']['name']: f['properties'] for f in json.load(open(os.path.join(H, 'hill/data/villages.geojson')))['features']}
VILL = ['Maranalloor', 'Puthoor', 'Velloor', 'Thirumittacode', 'Pilakkad']
L = pd.read_csv(os.path.join(H, 'hill/outputs/labels.csv'))[['id', 'label']]
CL = dict(zip(L.id, L.label)); CL.update(dict(zip(F.id, F.label)))
T = pd.read_csv(os.path.join(H, 'report/nf_todo.csv')); N = pd.read_csv(os.path.join(H, 'report/nf_labels.txt'), sep=' ', header=None, names=['i', 'label'])
CL.update(dict(zip(T.id.iloc[N.i], N.label)))  # Claude's visual check of the not-flagged patches
SRC = {i: 'random sample' for i in L.id}; SRC.update({i: 'flag check' for i in F.id}); SRC.update({i: 'not-flagged check' for i in T.id.iloc[N.i]})
for i in P.id:
    for s in 'ba': shutil.copy2(os.path.join(H, 'hill/outputs/chips', f'{i}_{s}.jpg'), os.path.join(OUT, 'images', f'{i}_{s}.jpg'))
pts = [dict(id=r.id, v=r.village, lon=round(r.lon, 6), lat=round(r.lat, 6), px=int(r.px), rf21=round(r.rf21, 3), rf5=round(r.rf5_deployed, 3), claude=str(CL.get(r.id, 'not checked')), src=SRC.get(r.id, ''))
       for r in P.sort_values(['village', 'rf21'], ascending=[True, False]).itertuples()]
vil = [dict(name=v, district=VP[v]['district'], cands=int((P.village == v).sum()), brid=VP[v]['before_rid'], bdate=VP[v]['before_date'], arid=VP[v]['after_rid'], adate=VP[v]['after_date']) for v in VILL]
html = open(os.path.join(H, 'checker_template.html'), encoding='utf8').read().replace('/*DATA*/', 'const PTS=' + json.dumps(pts) + ';const VIL=' + json.dumps(vil) + ';')
open(os.path.join(OUT, 'index.html'), 'w', encoding='utf8').write(html)
D = os.path.join(os.path.expanduser('~'), 'Desktop')
for f in ('Hilly_RF21_Simple_Report.pdf', 'Hilly_Model_Comparison_2025_2026.pdf'):
    if os.path.exists(os.path.join(D, f)): shutil.copy2(os.path.join(D, f), os.path.join(OUT, 'reports', f))
for f in ('all_flags.csv', 'hill_preds.csv', 'hill_eval.csv', 'hill_scored_sample.csv', 'h2h.csv', 'flag_extra.csv', 'flag_labels.txt', 'an_all_results.csv'):
    if os.path.exists(os.path.join(H, 'report', f)): shutil.copy2(os.path.join(H, 'report', f), os.path.join(OUT, 'data', f))
shutil.copy2(os.path.join(H, 'hill/outputs/labels.csv'), os.path.join(OUT, 'data', 'hill_random_sample_labels.csv'))
pd.DataFrame(pts).rename(columns={'v': 'village', 'claude': 'claude_label', 'src': 'label_source'}).to_csv(os.path.join(OUT, 'data', 'claude_labels_all_840.csv'), index=False)
for f in ('nf_todo.csv', 'nf_labels.txt'): shutil.copy2(os.path.join(H, 'report', f), os.path.join(OUT, 'data', f))
for f in ('compare.py', 'cnn.py', 'analyze.py', 'imp_fw.py', 'fw_hill.py', 'hill_eval.py', 'maps.py', 'report.py', 'flag_chips.py', 'simple_eval.py', 'simple_report.py', 'build_checker.py', 'checker_template.html'):
    if os.path.exists(os.path.join(H, f)): shutil.copy2(os.path.join(H, f), os.path.join(OUT, 'scripts', f))
print('saved', OUT, len(pts), 'patches')
