"""KML for Google Earth: village boundaries + every candidate patch coloured by result (TP / FP / FN / TN / unsure).
usage: python kml.py [model] [threshold]   default s5 0.7  (s5 = Simple-5, rf21, rf5)
Labels from outputs/labels.csv (Claude's check of the Wayback photos). -> outputs/Thrissur5_<model>_<thr>.kml"""
import os, sys, json, html
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
MOD = sys.argv[1] if len(sys.argv) > 1 else 's5'; THR = float(sys.argv[2]) if len(sys.argv) > 2 else .7
NAME = {'s5': 'Simple-5', 'rf21': 'RF-21', 'rf5': 'RF5'}[MOD]
S = pd.read_csv(os.path.join(O, 'scores.csv')).merge(pd.read_csv(os.path.join(O, 'labels.csv'))[['id', 'label']], on='id')
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(O, 'cands.geojson')))['features']}
V = json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']
def cls(r):
    if r.label == 'UNSURE': return 'UNSURE'
    real, f = r.label in ('NEW', 'CLEARED'), r[MOD] >= THR
    return 'TP' if f and real else 'FP' if f else 'FN' if real else 'TN'
S['res'] = S.apply(cls, axis=1)
# KML colours are aabbggrr
STY = {'TP': ('ff00c800', '9900c800', 'TP: flagged and real change (correct)'),
       'FP': ('ff0000ff', '990000ff', 'FP: flagged but no real change (false alarm)'),
       'FN': ('ff00a5ff', '9900a5ff', 'FN: real change the model missed'),
       'TN': ('ffb4b4b4', '80b4b4b4', 'TN: no change and not flagged (correct)'),
       'UNSURE': ('ffff00ff', '40ff00ff', 'UNSURE: photo not clear enough to decide')}
def ring(r): return ' '.join(f'{x:.6f},{y:.6f},0' for x, y in r)
def poly(g):
    ps = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
    return '<MultiGeometry>' + ''.join('<Polygon><outerBoundaryIs><LinearRing><coordinates>' + ring(p[0]) + '</coordinates></LinearRing></outerBoundaryIs>' +
                                       ''.join('<innerBoundaryIs><LinearRing><coordinates>' + ring(h) + '</coordinates></LinearRing></innerBoundaryIs>' for h in p[1:]) + '</Polygon>' for p in ps) + '</MultiGeometry>'
cnt = S.res.value_counts().to_dict(); n = lambda k: cnt.get(k, 0)
tp, fp, fn, tn = n('TP'), n('FP'), n('FN'), n('TN')
summ = f'{NAME} at {THR}: TP {tp}, FP {fp}, FN {fn}, TN {tn}, unsure {n("UNSURE")}. Precision {100 * tp / max(tp + fp, 1):.0f}%, recall {100 * tp / max(tp + fn, 1):.0f}%.'
k = [f'<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Thrissur 5 neighbouring hilly villages – {NAME} ≥ {THR}</name>',
     f'<description>{html.escape(summ)} Before photo 3 Feb 2025, after photo 5 May 2026 (Esri Wayback). Labels = Claude check of the photos.</description>',
     '<Style id="vil"><LineStyle><color>ffffffff</color><width>3</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>']
for s, (lc, pc, _) in STY.items():
    k.append(f'<Style id="{s}"><LineStyle><color>{lc}</color><width>2</width></LineStyle><PolyStyle><color>{pc}</color></PolyStyle></Style>')
k.append('<Folder><name>Village boundaries</name>')
for f in V:
    p = f['properties']; k.append(f'<Placemark><name>{p["name"]}</name><description>Thrissur, census code {p["code"]}</description><styleUrl>#vil</styleUrl>{poly(f["geometry"])}</Placemark>')
k.append('</Folder>')
for s in ('TP', 'FN', 'FP', 'TN', 'UNSURE'):
    sub = S[S.res == s].sort_values(MOD, ascending=False)
    k.append(f'<Folder><name>{STY[s][2]} ({len(sub)})</name>')
    for r in sub.itertuples():
        d = (f'Village: {r.village}<br>My check: {r.label}<br>Result: {s}<br>Simple-5 {r.s5:.2f} | RF-21 {r.rf21:.2f} | RF5 {r.rf5:.2f}<br>Size {r.px} px ({r.px / 100:.2f} ha)<br>'
             f'<a href="https://livingatlas.arcgis.com/wayback/#mapCenter={r.lon}%2C{r.lat}%2C18&mode=explore&active=52304">Wayback before</a> | '
             f'<a href="https://livingatlas.arcgis.com/wayback/#mapCenter={r.lon}%2C{r.lat}%2C18&mode=explore&active=3692">Wayback after</a>')
        k.append(f'<Placemark><name>{r.id} {s}</name><description><![CDATA[{d}]]></description><styleUrl>#{s}</styleUrl>{poly(G[r.id])}</Placemark>')
    k.append('</Folder>')
k.append('</Document></kml>')
out = os.path.join(O, f'Thrissur5_{NAME}_{THR}.kml'); open(out, 'w', encoding='utf8').write('\n'.join(k)); print(out); print(summ)
