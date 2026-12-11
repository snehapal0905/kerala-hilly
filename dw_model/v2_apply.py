"""v2 step 4: score 2025->2026 candidates on all 5 villages with the back-tested model. -> outputs/v2/shortlist_2025_2026.csv (+ .kml)"""
import os, pickle, json, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'outputs', 'v2')
M = pickle.load(open(os.path.join(OUT, 'model_loose.pkl'), 'rb')); C = pd.read_csv(os.path.join(OUT, 'cand_2025_2026.csv'))
C['score'] = M['model'].predict_proba(C[M['feats']].fillna(0).values)[:, 1].round(3)
C['tier'] = pd.cut(C.score, [-1, .6, .7, 2], labels=['C: no', 'B: check (~72%)', 'A: high (~85%)'], right=False)
C.sort_values('score', ascending=False).to_csv(os.path.join(OUT, 'shortlist_2025_2026.csv'), index=False)
print(C.groupby(['village', 'tier'], observed=False).size().unstack().to_string()); print(C.score.describe().round(3))
G = {}
for f in json.load(open(os.path.join(OUT, 'cand_2025_2026.geojson')))['features']: G.setdefault(f['properties']['id'], []).append(f['geometry']['coordinates'][0])
pm = []
for r in C[C.score >= .6].sort_values('score', ascending=False).itertuples():
    polys = ''.join('<Polygon><outerBoundaryIs><LinearRing><coordinates>%s</coordinates></LinearRing></outerBoundaryIs></Polygon>' % ' '.join('%f,%f,0' % (x, y) for x, y in ring) for ring in G[r.id])
    pm.append('<Placemark><name>%s</name><description>%s, score %.2f, %s</description><styleUrl>#%s</styleUrl><MultiGeometry><Point><coordinates>%f,%f,0</coordinates></Point>%s</MultiGeometry></Placemark>'
              % (r.id, r.village, r.score, r.tier, 'a' if r.score >= .7 else 'b', r.lon, r.lat, polys))
kml = ('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>v2 shortlist 2025-2026</name>'
       '<Style id="a"><LineStyle><color>ff0000ff</color><width>3</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>'
       '<Style id="b"><LineStyle><color>ff00ffff</color><width>2</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>' + ''.join(pm) + '</Document></kml>')
open(os.path.join(OUT, 'shortlist_2025_2026.kml'), 'w').write(kml); print('kml placemarks', len(pm))
