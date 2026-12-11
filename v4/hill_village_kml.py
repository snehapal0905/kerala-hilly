"""One KML per hilly village (Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode). RF5 (current model, unchanged).
Folders: RF5 >= 0.35 (recommended, visible) and RF5 >= 0.5 (standard, hidden), each split TP/FP/FN/TN/Unsure.
Labels = photo check (before ~Feb 2025, after ~Apr/May 2026). -> Desktop/Hilly_Change_Check/kml_villages/<Village>_RF5.kml"""
import os, json, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Hilly_Change_Check', 'kml_villages'); os.makedirs(OUT, exist_ok=True)
S = pd.read_csv(os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check/data/claude_labels_all_840.csv'))
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(H, 'hill/outputs/cands.geojson')))['features']}
V = {f['properties']['name']: f for f in json.load(open(os.path.join(H, 'hill/data/villages.geojson')))['features']}
STY = {'TP': ('ff00c800', '9900c800', 'TP – flagged, real change (correct)'), 'FP': ('ff0000ff', '990000ff', 'FP – flagged, no real change (false alarm)'),
       'FN': ('ff00a5ff', '9900a5ff', 'FN – real change missed'), 'TN': ('ffb4b4b4', '80b4b4b4', 'TN – no change, not flagged (correct)'), 'UNSURE': ('ffff00ff', '40ff00ff', 'Unsure – photo not clear')}
def ring(r): return ' '.join(f'{x:.6f},{y:.6f},0' for x, y in r)
def poly(g):
    ps = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
    return '<MultiGeometry>' + ''.join('<Polygon><outerBoundaryIs><LinearRing><coordinates>' + ring(p[0]) + '</coordinates></LinearRing></outerBoundaryIs>' +
           ''.join('<innerBoundaryIs><LinearRing><coordinates>' + ring(h) + '</coordinates></LinearRing></innerBoundaryIs>' for h in p[1:]) + '</Polygon>' for p in ps) + '</MultiGeometry>'
def res(r, t):
    if r.claude_label in ('UNSURE', 'not checked'): return 'UNSURE'
    real, f = r.claude_label in ('NEW', 'CLEARED'), r.rf5 >= t
    return 'TP' if f and real else 'FP' if f else 'FN' if real else 'TN'
rows = []
for v, vf in V.items():
    p = vf['properties']; D = S[S.village == v]
    k = [f'<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{v} ({p["district"]}) – RF5 change check 2025 to 2026</name>',
         f'<description>Before photo {p["before_date"]}, after photo {p["after_date"]}. {len(D)} candidate patches, each checked on the photos. Green TP, red FP, orange FN, grey TN, magenta unsure.</description>',
         '<Style id="vil"><LineStyle><color>ffffffff</color><width>3</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>']
    for s, (lc, pc, _) in STY.items(): k.append(f'<Style id="{s}"><LineStyle><color>{lc}</color><width>2</width></LineStyle><PolyStyle><color>{pc}</color></PolyStyle></Style>')
    k.append(f'<Placemark><name>{v} village boundary</name><styleUrl>#vil</styleUrl>{poly(vf["geometry"])}</Placemark>')
    for t, vis, nm in ((.35, 1, 'RF5 ≥ 0.35'),):
        R = D.assign(res=[res(r, t) for r in D.itertuples()]); c = R.res.value_counts().to_dict(); n = lambda x: c.get(x, 0)
        tp, fp, fn, tn = n('TP'), n('FP'), n('FN'), n('TN')
        rows.append(dict(Village=v, District=p['district'], Threshold=t, TP=tp, FP=fp, FN=fn, TN=tn, Unsure=n('UNSURE'), Precision=f'{100 * tp / max(tp + fp, 1):.0f}%', Recall=f'{100 * tp / max(tp + fn, 1):.0f}%'))
        k.append(f'<Folder><name>{nm}: TP {tp}, FP {fp}, FN {fn}, TN {tn}</name><visibility>{vis}</visibility>')
        for s in ('TP', 'FP', 'FN', 'TN', 'UNSURE'):
            sub = R[R.res == s].sort_values('rf5', ascending=False)
            k.append(f'<Folder><name>{STY[s][2]} ({len(sub)})</name><visibility>{vis}</visibility>')
            for r in sub.itertuples():
                d = (f'Village: {v}<br>Photo check: {r.claude_label}<br>RF5 score: {r.rf5:.2f} (threshold {t})<br>Result: {s}<br>Size {r.px} px ({r.px / 100:.2f} ha)<br>'
                     f'<a href="https://livingatlas.arcgis.com/wayback/#mapCenter={r.lon}%2C{r.lat}%2C18&mode=explore&active={p["before_rid"]}">Wayback before</a> | '
                     f'<a href="https://livingatlas.arcgis.com/wayback/#mapCenter={r.lon}%2C{r.lat}%2C18&mode=explore&active={p["after_rid"]}">Wayback after</a>')
                k.append(f'<Placemark><name>{r.id} {s}</name><visibility>{vis}</visibility><description><![CDATA[{d}]]></description><styleUrl>#{s}</styleUrl>{poly(G[r.id])}</Placemark>')
            k.append('</Folder>')
        k.append('</Folder>')
    k.append('</Document></kml>'); open(os.path.join(OUT, f'{v}_RF5.kml'), 'w', encoding='utf8').write('\n'.join(k))
E = pd.DataFrame(rows)
for t in (.35,):
    e = E[E.Threshold == t]; tp, fp, fn, tn = e.TP.sum(), e.FP.sum(), e.FN.sum(), e.TN.sum()
    rows.append(dict(Village='All 5', District='', Threshold=t, TP=tp, FP=fp, FN=fn, TN=tn, Unsure=e.Unsure.sum(), Precision=f'{100 * tp / (tp + fp):.0f}%', Recall=f'{100 * tp / (tp + fn):.0f}%'))
E = pd.DataFrame(rows); E.to_csv(os.path.join(OUT, 'RF5_results_0.35.csv'), index=False); print(E.to_string(index=False))
