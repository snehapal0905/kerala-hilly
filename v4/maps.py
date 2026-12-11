"""Static maps for the hilly report -> report/fig_*.png
fig_kerala.png : 20 villages on an Esri basemap, coloured by test group
fig_hill_<name>.png : each hilly village, Esri 2026 photo, candidates + checked labels (+ model flags if hill_preds.csv exists)"""
import os, io, json, math, requests, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP, Patch
from matplotlib.lines import Line2D
from PIL import Image
from shapely.geometry import shape
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report'); TC = os.path.join(R, 'tiles'); os.makedirs(TC, exist_ok=True)
ses = requests.Session(); ses.headers['User-Agent'] = 'map-report'
def t2ll(x, y, z):
    n = 2 ** z; lon = x / n * 360 - 180; lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))); return lon, lat
def ll2t(lon, lat, z):
    n = 2 ** z; x = (lon + 180) / 360 * n; y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n; return x, y
def tile(url, key):
    f = os.path.join(TC, key + '.jpg')
    if not os.path.exists(f):
        r = ses.get(url, timeout=30); r.raise_for_status(); open(f, 'wb').write(r.content)
    return Image.open(f).convert('RGB')
def basemap(ax, lon0, lat0, lon1, lat1, z, rid=None):
    x0, y0 = ll2t(lon0, lat1, z); x1, y1 = ll2t(lon1, lat0, z)
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    im = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            if rid: u = f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rid}/{z}/{ty}/{tx}'
            else: u = f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{ty}/{tx}'
            im.paste(tile(u, f'{rid or "topo"}_{z}_{tx}_{ty}'), ((tx - tx0) * 256, (ty - ty0) * 256))
    L0, T0 = t2ll(tx0, ty0, z); L1, B1 = t2ll(tx1 + 1, ty1 + 1, z)
    # Web Mercator rows are not linear in lat; at village / state scale over Kerala (8-13 N) the error is < 1 px for our extents
    ax.imshow(np.asarray(im), extent=(L0, L1, B1, T0), aspect='auto', zorder=0)
    ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1); ax.set_aspect(1 / math.cos(math.radians((lat0 + lat1) / 2)))
def polys(g):
    return [g] if g.geom_type == 'Polygon' else list(g.geoms)
GRP = {'T1': ('../v3/data', '#1f6fd1', 'Test 1 villages'), 'T2': ('../v3b/data', '#7a3fc2', 'Test 2 villages'), 'T3': ('../v3c/data', '#e08a00', 'Test 3 villages'), 'HILL': ('hill/data', '#d6262f', '5 hilly villages (new blind test)')}
V = []
for t, (d, c, _) in GRP.items():
    for f in json.load(open(os.path.join(H, d, 'villages.geojson')))['features']:
        V.append(dict(test=t, name=f['properties']['name'], g=shape(f['geometry']), c=c))
TER = pd.read_csv(os.path.join(H, 'village_terrain.csv')).set_index('name')
def kerala():
    fig, ax = plt.subplots(figsize=(6.2, 8.2), dpi=170)
    basemap(ax, 74.75, 8.15, 77.55, 12.85, 8)
    for v in V:
        for p in polys(v['g']): ax.add_patch(MP(np.asarray(p.exterior.coords), fc=v['c'], ec='k', lw=.4, alpha=.9, zorder=3))
        c = v['g'].centroid; big = v['test'] == 'HILL'
        ax.plot(c.x, c.y, 'o', ms=7 if big else 5, mfc=v['c'], mec='white', mew=1, zorder=4)
        off = {'Pattannur': (6, -10), 'Malapattam': (6, 2), 'Veliyankode': (-78, 4), 'Perumpadappa': (-86, -10), 'Pilakkad': (8, -12),
               'Thirumittacode': (8, 2), 'Parudur': (-52, 4), 'Kiralur': (6, -6), 'Manjapra': (6, -12), 'Mookkannoor': (6, 2), 'Karumathra': (-76, 0),
               'Chempu': (-50, 2), 'Velloor': (8, 0), 'Thalayazham': (6, -8), 'Maranalloor': (-90, -4), 'Vellanad': (6, 0)}.get(v['name'], (6, -3))
        ax.annotate(f"{v['name']} ({TER.slope[v['name']]:.1f}°)", (c.x, c.y), xytext=off, textcoords='offset points', fontsize=6.3 if not big else 7,
                    fontweight='bold' if big else 'normal', color='k', zorder=5, bbox=dict(fc='white', ec='none', alpha=.75, pad=.6))
    ax.legend(handles=[Patch(fc=c, ec='k', label=l) for _, c, l in GRP.values()], loc='lower left', fontsize=7.5, framealpha=.9)
    ax.set_title('20 study villages (mean slope in brackets)', fontsize=10); ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(R, 'fig_kerala.png')); plt.close(fig)
LC = {'NEW': '#ff2d2d', 'CLEARED': '#ffb000', 'NO': '#33d1ff', 'UNSURE': '#bbbbbb'}
def hill_maps():
    C = {f['properties']['id']: shape(f['geometry']) for f in json.load(open(os.path.join(H, 'hill/outputs/cands.geojson')))['features']}
    LB = pd.read_csv(os.path.join(H, 'hill/outputs/labels.csv')).set_index('id').label
    PF = os.path.join(R, 'hill_preds.csv'); P = pd.read_csv(PF).set_index('id') if os.path.exists(PF) else None
    props = {f['properties']['name']: f['properties'] for f in json.load(open(os.path.join(H, 'hill/data/villages.geojson')))['features']}
    for v in [v for v in V if v['test'] == 'HILL']:
        b = v['g'].bounds; pad = .004; lon0, lat0, lon1, lat1 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
        span = max(lon1 - lon0, lat1 - lat0); z = 15 if span < .05 else 14 if span < .1 else 13
        fig, ax = plt.subplots(figsize=(7, 7), dpi=160)
        basemap(ax, lon0, lat0, lon1, lat1, z, props[v['name']]['after_rid'])
        for p in polys(v['g']): ax.plot(*np.asarray(p.exterior.coords).T, color='yellow', lw=1.3, zorder=3)
        pre = v['name'][:3].upper()
        for i, g in C.items():
            if not i.startswith(pre): continue
            lab = LB.get(i); lab = None if lab is None else ('NO' if str(lab).startswith('NO') else lab)
            c = LC.get(lab, 'white'); w = 1.4 if lab else .5
            for p in polys(g): ax.add_patch(MP(np.asarray(p.exterior.coords), fc='none', ec=c, lw=w, alpha=1 if lab else .6, zorder=4))
            if P is not None and i in P.index and P.flag[i] == 1:
                ce = g.centroid; ax.plot(ce.x, ce.y, marker='o', ms=9, mfc='none', mec='#00ff66', mew=1.6, zorder=6)
        hs = [Line2D([], [], color='white', lw=1, label='candidate, not checked')] + [Line2D([], [], color=c, lw=2, label=k + (' (real change)' if k in ('NEW', 'CLEARED') else '')) for k, c in LC.items()]
        if P is not None: hs.append(Line2D([], [], marker='o', ls='', mfc='none', mec='#00ff66', mew=1.6, ms=9, label='flagged by RF-21 (score >= 0.5)'))
        ax.legend(handles=hs, loc='lower right', fontsize=6.5, framealpha=.85)
        ax.set_title(f"{v['name']} ({props[v['name']]['district']}), Esri photo {props[v['name']]['after_date'][:7]}, slope {TER.slope[v['name']]:.1f}°", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); fig.tight_layout(); fig.savefig(os.path.join(R, f"fig_hill_{v['name']}.png")); plt.close(fig)
        print('map', v['name'], z)
if __name__ == '__main__':
    kerala(); hill_maps()
