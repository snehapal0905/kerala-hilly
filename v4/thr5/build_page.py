"""Builds Desktop/Thrissur_5_Villages_Check: local page (same type as Hilly_Change_Check) + KML files + data + scripts."""
import os, json, shutil, re
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Thrissur_5_Villages_Check')
for d in ('images', 'kml', 'data', 'scripts'): os.makedirs(os.path.join(OUT, d), exist_ok=True)
S = pd.read_csv(os.path.join(O, 'scores.csv')).merge(pd.read_csv(os.path.join(O, 'labels.csv'))[['id', 'label']], on='id')
VP = [f['properties'] for f in json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']]
for i in S.id:
    for s in 'ba': shutil.copy2(os.path.join(O, 'chips', f'{i}_{s}.jpg'), os.path.join(OUT, 'images', f'{i}_{s}.jpg'))
pts = [dict(id=r.id, v=r.village, lon=round(r.lon, 6), lat=round(r.lat, 6), px=int(r.px), s5=round(r.s5, 3), rf21=round(r.rf21, 3), rf5=round(r.rf5, 3), claude=r.label, src='Claude photo check')
       for r in S.sort_values(['village', 's5'], ascending=[True, False]).itertuples()]
vil = [dict(name=p['name'], district=p['district'], cands=int((S.village == p['name']).sum()), brid=p['before_rid'], bdate=p['before_date'], arid=p['after_rid'], adate=p['after_date'])
       for p in sorted(VP, key=lambda p: p['name'])]
kml = []
for m, nm, thr in (('s5', 'Simple-5', .7), ('s5', 'Simple-5', .5), ('rf21', 'RF-21', .5), ('rf21', 'RF-21', .7), ('rf5', 'RF5', .5), ('rf5', 'RF5', .7)):
    f = f'Thrissur5_{nm}_{thr}.kml'; shutil.copy2(os.path.join(O, f), os.path.join(OUT, 'kml', f))
    real = S.label.isin(['NEW', 'CLEARED']); fl = S[m] >= thr; un = S.label == 'UNSURE'
    kml.append(dict(file=f, name=nm, thr=thr, main=(m == 's5' and thr == .7), TP=int((fl & real).sum()), FP=int((fl & ~real & ~un).sum()),
                    FN=int((~fl & real).sum()), TN=int((~fl & ~real & ~un).sum()), UNSURE=int(un.sum())))
formula = open(os.path.join(O, 'simple5_formula.txt')).read().strip().replace('\n', '<br>')
html = open(os.path.join(H, 'thr5_template.html'), encoding='utf8').read()
html = html.replace('/*FORMULA*/', formula).replace('/*DATA*/', 'const PTS=' + json.dumps(pts) + ';const VIL=' + json.dumps(vil) + ';const KML=' + json.dumps(kml) + ';')
open(os.path.join(OUT, 'index.html'), 'w', encoding='utf8').write(html)
S[['id', 'village', 'lon', 'lat', 'px', 's5', 'rf21', 'rf5', 'label']].rename(columns={'s5': 'simple5', 'label': 'claude_label'}).to_csv(os.path.join(OUT, 'data', 'thrissur5_scores_labels.csv'), index=False)
for f in ('cands.csv', 'cands.geojson', 'simple5_formula.txt'): shutil.copy2(os.path.join(O, f), os.path.join(OUT, 'data', f))
shutil.copy2(os.path.join(H, 'data', 'villages.geojson'), os.path.join(OUT, 'data', 'villages.geojson'))
for f in ('make_villages.py', 'extract.py', 'candidates.py', 'chips.py', 'sheets.py', 'score.py', 'kml.py', 'make_template.py', 'build_page.py'):
    shutil.copy2(os.path.join(H, f), os.path.join(OUT, 'scripts', f))
print('saved', OUT, len(pts)); print(pd.DataFrame(kml).to_string(index=False))
