"""2025 -> 2026 change report, all 5 villages: what changed at each shortlisted site.
Per site: Wayback 2025 hi-res photo (context), Sentinel-2 true colour Jan-Mar 2025 vs Jan-Mar 2026, DW built 2025 vs 2026, and the change numbers.
-> outputs/v2/report/change_2025_2026.pdf + change_2025_2026_summary.png + change_2025_2026_sites.csv"""
import os, io, math, json, numpy as np, pandas as pd, rasterio, requests
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pyproj import Transformer
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data'); OUT = os.path.join(HERE, 'outputs', 'v2'); RD = os.path.join(OUT, 'report'); TD = os.path.join(OUT, 'tiles')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
INK, MUTED, V2, LB, BAD, A4 = '#1f2328', '#6b7280', '#2563eb', '#93c5fd', '#dc2626', (11.69, 8.27)
BN = json.load(open(os.path.join(DATA, 'v2_bands.json')))
S = pd.read_csv(os.path.join(OUT, 'shortlist_2025_2026.csv')); S = S[S.score >= .6].sort_values(['score'], ascending=False).reset_index(drop=True)
S['tier'] = np.where(S.score >= .7, 'A', 'B')
GEO = {}
for f in json.load(open(os.path.join(OUT, 'cand_2025_2026.geojson')))['features']: GEO.setdefault(f['properties']['id'], []).append(f['geometry']['coordinates'][0])
VB = {f['properties']['village_name']: f['geometry'] for f in json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))['features']}
R = {}
def ras(v, y):
    k = (v, y)
    if k not in R:
        with rasterio.open(os.path.join(DATA, '%s_v2_%s.tif' % (v.replace(' ', '_'), y))) as r: R[k] = (r.read().astype('f4'), r.transform, r.crs)
    return R[k]
def what_changed(r):
    """plain-English reading of the change numbers"""
    out = []
    out.append('built-up %.2f -> %.2f' % (r.base, r.now))
    if r.d_trees <= -0.08: out.append('trees down %.2f' % -r.d_trees)
    if r.d_ndvi <= -0.05: out.append('greenery down')
    if r.d_bright >= 0.008: out.append('ground/roof brighter')
    if r.d_red >= 0.08: out.append('red soil exposed')
    if r.d_bare >= 0.03: out.append('bare ground up')
    return ', '.join(out)
S['what_changed'] = S.apply(what_changed, axis=1)
S['area_m2'] = S.px * 100
S[['id', 'village', 'tier', 'score', 'lat', 'lon', 'area_m2', 'base', 'now', 'd_trees', 'd_ndvi', 'd_bright', 'd_red', 'what_changed']].round(4).to_csv(os.path.join(OUT, 'change_2025_2026_sites.csv'), index=False)
HALF = 15  # 150 m each side -> 300 m window, same as the Google photo
def s2chip(v, y, lon, lat, cid):
    A, tr, crs = ras(v, y); to = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    x, yy = to(lon, lat); c, r = ~tr * (x, yy); c, r = int(c), int(r)
    def band(n): return A[BN['v2_%s' % y].index(n)] / 10000.
    rgb = np.dstack([band('B4'), band('B3'), band('B2')])
    pad = np.pad(rgb, ((HALF, HALF), (HALF, HALF), (0, 0)))
    w = pad[r:r + 2 * HALF, c:c + 2 * HALF]
    w = np.clip((w / 0.16) ** (1 / 1.6), 0, 1)
    im = Image.fromarray((w * 255).astype('u1')).resize((360, 360), Image.BICUBIC); d = ImageDraw.Draw(im); k = 360 / (2 * HALF)
    for ring in GEO[cid]:
        pts = []
        for lo, la in ring:
            px_, py_ = ~tr * to(lo, la); pts.append(((px_ - c + HALF) * k, (py_ - r + HALF) * k))
        d.polygon(pts, outline=(255, 220, 0), width=2)
    return np.asarray(im)
def dwchip(v, y, lon, lat):
    A, tr, crs = ras(v, y); to = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    c, r = ~tr * to(lon, lat); c, r = int(c), int(r)
    b = np.pad(A[BN['v2_%s' % y].index('p_built')] / 250., HALF); return b[r:r + 2 * HALF, c:c + 2 * HALF]
Z, NT = 18, 2
def txy(la, lo): n = 2 ** Z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
ses = requests.Session(); ses.headers['User-Agent'] = 'geo-research-client'
def tile(rid, x, y):
    p = os.path.join(TD, '%s_%d_%d.jpg' % (rid, x, y))
    if os.path.exists(p): return Image.open(p).convert('RGB')
    for _ in range(3):
        try:
            q = ses.get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y, x), timeout=60)
            if q.ok and q.content[:2] in (b'\xff\xd8', b'\x89P'):
                im = Image.open(io.BytesIO(q.content)).convert('RGB'); im.save(p, quality=90); return im
        except Exception: pass
    return Image.new('RGB', (256, 256), (40, 40, 40))
def wbchip(cid, lat, lon, rid='58924'):
    fx, fy = txy(lat, lon); x0, y0 = int(fx - NT / 2 + .5), int(fy - NT / 2 + .5); im = Image.new('RGB', (256 * NT, 256 * NT))
    for dx in range(NT):
        for dy in range(NT): im.paste(tile(rid, x0 + dx, y0 + dy), (dx * 256, dy * 256))
    d = ImageDraw.Draw(im)
    for ring in GEO[cid]: d.polygon([((txy(a, o)[0] - x0) * 256, (txy(a, o)[1] - y0) * 256) for o, a in ring], outline=(255, 220, 0), width=3)
    return np.asarray(im)
def page(title, sub=None):
    f = plt.figure(figsize=A4); f.text(.04, .955, title, fontsize=17, weight='bold', color=INK)
    if sub: f.text(.04, .925, sub, fontsize=10, color=MUTED)
    return f
def vmap(ax, v):
    g = VB[v]; polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
    for p in polys:
        xs, ys = zip(*p[0]); ax.fill(xs, ys, fc='#f3f4f6', ec='#9ca3af', lw=1)
    s = S[S.village == v]
    for t, c, m, z in (('B', LB, 'o', 3), ('A', V2, '*', 4)):
        q = s[s.tier == t]; ax.scatter(q.lon, q.lat, s=80 if t == 'A' else 30, c=c, marker=m, ec='white', lw=.6, zorder=z, label='Tier A (%d)' % len(q) if t == 'A' else 'Tier B (%d)' % len(q))
    for r in s[s.tier == 'A'].itertuples(): ax.annotate(r.id[-4:], (r.lon, r.lat), xytext=(4, 4), textcoords='offset points', fontsize=7, color=INK)
    ax.set_aspect(1 / math.cos(math.radians(s.lat.mean() if len(s) else 11.7))); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(v, fontsize=11, weight='bold', loc='left'); ax.legend(frameon=False, fontsize=7.5, loc='lower left')

def summary():
    f = plt.figure(figsize=(16.5, 11.7)); f.text(.03, .965, 'What changed from 2025 to 2026: 5 Wayanad villages', fontsize=21, weight='bold', color=INK)
    f.text(.03, .94, 'v2 pipeline on Jan-Mar 2025 vs Jan-Mar 2026 satellite data. 899 change patches found, 77 kept: 16 Tier A (expected ~85% real) and 61 Tier B (~72%).', fontsize=10.5, color=MUTED)
    vs = ['Sulthanbathery', 'Purakkadi', 'Edavaka', 'Muttil South', 'Kunnathidavaka']
    for i, v in enumerate(vs): vmap(f.add_axes([.02 + i * .195, .52, .18, .38]), v)
    ax = f.add_axes([.06, .08, .28, .34]); a = [int(((S.village == v) & (S.tier == 'A')).sum()) for v in vs]; b = [int(((S.village == v) & (S.tier == 'B')).sum()) for v in vs]
    y = np.arange(5)[::-1]; ax.barh(y, a, color=V2, height=.6, label='Tier A'); ax.barh(y, b, left=a, color=LB, height=.6, label='Tier B')
    for yi, ai, bi in zip(y, a, b): ax.text(ai + bi + .4, yi, '%d A + %d B' % (ai, bi), va='center', fontsize=9)
    ax.set_yticks(y, vs); ax.set_xlim(0, 32); ax.legend(frameon=False); ax.set_xlabel('sites'); ax.set_title('Sites per village', loc='left', fontsize=12, weight='bold')
    ax = f.add_axes([.38, .02, .6, .42]); ax.axis('off'); ax.set_title('Tier A sites: what changed (2025 -> 2026)', loc='left', fontsize=12, weight='bold')
    t = S[S.tier == 'A'][['id', 'village', 'score', 'area_m2', 'what_changed']].copy(); t['score'] = t.score.map('%.2f'.__mod__); t['area_m2'] = t.area_m2.map('{:,}'.format)
    tb = ax.table(cellText=t.values, colLabels=['site', 'village', 'score', 'area (m2)', 'what changed'], loc='upper center', colWidths=[.15, .14, .06, .08, .57], cellLoc='left')
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.32)
    for (r_, c_), cell in tb.get_celld().items():
        cell.set_edgecolor('#e5e7eb')
        if r_ == 0: cell.set_facecolor('#f3f4f6'); cell.set_text_props(weight='bold')
    f.savefig(os.path.join(RD, 'change_2025_2026_summary.png'), dpi=150); return f

with PdfPages(os.path.join(RD, 'change_2025_2026.pdf')) as pdf:
    f = summary(); pdf.savefig(f); plt.close(f)
    f = page('How to read the site pages', 'Each site page shows one location, 300 m across, with the detected patch outlined in yellow.')
    txt = ['Panel 1  Google high-resolution photo from 2025 (the newest available). Shows what was there before.',
           'Panel 2  Sentinel-2 satellite image, Jan-Mar 2025 (10 m pixels).',
           'Panel 3  Sentinel-2 satellite image, Jan-Mar 2026 (10 m pixels). Compare with panel 2: new bare red soil,',
           '            a bright new roof, or cleared trees inside the yellow outline is the change.',
           'Panel 4  Dynamic World built-up probability, 2025 vs 2026 (dark = low, yellow = high).',
           '', 'Change numbers under each site:',
           '  built-up 0.15 -> 0.39   Dynamic World built-up probability, 2025 -> 2026 (median over the patch)',
           '  trees down              Dynamic World tree probability fell by at least 0.08',
           '  greenery down           NDVI (vegetation index) fell by at least 0.05',
           '  ground/roof brighter    visible brightness rose (new roof, concrete or cleared soil)',
           '  red soil exposed        red/blue ratio rose: typical of fresh laterite digging in Wayanad',
           '', 'Score: v2 model score. Tier A (0.7 or more) was 85% correct in the photo back-test; Tier B (0.6-0.7) was 72%.',
           'No 2026 high-resolution photo exists yet, so each site still needs a check in Google Earth Pro history.']
    for i, l in enumerate(txt): f.text(.06, .85 - i * .045, l, fontsize=11, color=INK, family='DejaVu Sans Mono' if l.startswith('  ') else 'DejaVu Sans')
    pdf.savefig(f); plt.close(f)
    n = 0
    for tier, title in (('A', 'Tier A (high confidence)'), ('B', 'Tier B (medium confidence)')):
        T = S[S.tier == tier].sort_values(['village', 'score'], ascending=[True, False]).reset_index(drop=True)
        for p in range(math.ceil(len(T) / 2)):
            f = page('%s  -  sites %d-%d of %d' % (title, p * 2 + 1, min(p * 2 + 2, len(T)), len(T)))
            for j in range(2):
                k = p * 2 + j
                if k >= len(T): break
                r = T.iloc[k]; y0 = .5 - j * .45
                f.text(.04, y0 + .375, '%s   %s   score %.2f   area %s m2   (%.5f, %.5f)' % (r.id, r.village, r.score, format(int(r.area_m2), ','), r.lat, r.lon), fontsize=10.5, weight='bold', color=INK)
                f.text(.04, y0 + .35, 'What changed: ' + r.what_changed, fontsize=9.5, color=V2)
                ims = [(wbchip(r.id, r.lat, r.lon), 'Google photo 2025'), (s2chip(r.village, 2025, r.lon, r.lat, r.id), 'Sentinel-2  Jan-Mar 2025'),
                       (s2chip(r.village, 2026, r.lon, r.lat, r.id), 'Sentinel-2  Jan-Mar 2026')]
                for i, (im, lab) in enumerate(ims):
                    ax = f.add_axes([.04 + i * .19, y0, .18, .33]); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(lab, fontsize=8.5, color=MUTED)
                for i, y in enumerate((2025, 2026)):
                    ax = f.add_axes([.62 + i * .17, y0 + .03, .16, .27]); ax.imshow(dwchip(r.village, y, r.lon, r.lat), cmap='viridis', vmin=0, vmax=.7)
                    ax.plot([HALF], [HALF], marker='+', color='red', ms=10); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('DW built-up %d' % y, fontsize=8.5, color=MUTED)
                n += 1
            pdf.savefig(f); plt.close(f)
print('sites', n, '->', RD)
