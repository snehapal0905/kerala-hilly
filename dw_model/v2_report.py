"""Visual report of the v2 full test -> outputs/v2/report/v2_summary.png + v2_full_report.pdf
Pages: summary dashboard, pipeline, every test as chart + table, then photo galleries (Wayback before | after, patch in yellow)."""
import os, io, math, json, threading, requests, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'outputs', 'v2'); RD = os.path.join(OUT, 'report'); TD = os.path.join(OUT, 'tiles')
os.makedirs(RD, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999', 'axes.labelcolor': '#333', 'xtick.color': '#555', 'ytick.color': '#555'})
INK, MUTED, V2, GREY, GOOD, BAD, WARN = '#1f2328', '#6b7280', '#2563eb', '#b8bec7', '#16a34a', '#dc2626', '#d97706'
A4 = (11.69, 8.27)
# ---------------- data ----------------
C = pd.read_csv(os.path.join(OUT, 'cand_2023_2025.csv')); L = pd.read_csv(os.path.join(OUT, 'labels_2023_2025.csv'))
ALL = C.merge(L[['id', 'label']], on='id')
D = ALL[ALL.label.isin(['NEW', 'CLEARED', 'NO'])].reset_index(drop=True); D['y'] = D.label.isin(['NEW', 'CLEARED']).astype(int)
FEATS = ['px', 'fill', 'base', 'now', 'now_max', 'rise', 'rise_max', 'mrise_min', 'mrise_n15', 'contrast', 'bfreq0', 'bfreq1', 'd_bfreq',
         'trees0', 'trees1', 'd_trees', 'bare0', 'bare1', 'crops1', 'grass1', 'shrub1', 'bright1', 'd_bright', 'red1', 'd_red',
         'ndvi1', 'd_ndvi', 'ndbi1', 'd_ndbi', 'bsi1', 'd_bsi', 'b11_1', 'b2_1', 'dvv', 'dvh', 'vv1', 'slope', 'old_frac', 'old_dens', 'dw_dens']
X = D[FEATS].fillna(0).values; o = np.zeros(len(D))
for v in D.village.unique():
    tr, te = (D.village != v).values, (D.village == v).values
    o[te] = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=-1).fit(X[tr], D.y[tr]).predict_proba(X[te])[:, 1]
D['score'] = o
SW = pd.read_csv(os.path.join(OUT, 'fulltest_sweep.csv')); PV = pd.read_csv(os.path.join(OUT, 'fulltest_village.csv'))
ST = pd.read_csv(os.path.join(OUT, 'fulltest_stability.csv')); AB = pd.read_csv(os.path.join(OUT, 'fulltest_ablation.csv')); ME = pd.read_csv(os.path.join(OUT, 'fulltest_methods.csv'))
SL = pd.read_csv(os.path.join(OUT, 'shortlist_2025_2026.csv')); LP = pd.read_csv(os.path.join(OUT, 'shortlist_latest_photo.csv'))
r3 = (D.base < .30) & (D.rise >= .15) & (D.mrise_n15 >= 2) & (D.d_trees < 0) & (D.px >= 4) & (D.old_frac < .1)
pct = lambda x: '%d%%' % round(100 * x)

def page(title, sub=None):
    f = plt.figure(figsize=A4); f.text(.04, .955, title, fontsize=17, weight='bold', color=INK)
    if sub: f.text(.04, .925, sub, fontsize=10, color=MUTED)
    return f
def table(ax, df, col_w=None, bold_row=None, fs=8.5, hl=None):
    ax.axis('off'); t = ax.table(cellText=df.values, colLabels=list(df.columns), loc='upper center', cellLoc='center', colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.45)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor('#e5e7eb')
        if r == 0: cell.set_facecolor('#f3f4f6'); cell.set_text_props(weight='bold', color=INK)
        elif bold_row is not None and r - 1 in bold_row: cell.set_facecolor('#e7f1fb'); cell.set_text_props(weight='bold')
    return t
def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, fmt(b.get_height()), ha='center', va='bottom', fontsize=8, color=INK)

# ---------------- charts (reused on summary + detail pages) ----------------
MSEL = ['DW >= 0.4', 'DW >= 0.5', 'Rule 3', 'Rule 3 + filter + DW >= 0.4', 'v2 >= 0.6', 'v2 >= 0.7']
MLAB = ['DW built\n>= 0.4', 'DW built\n>= 0.5', 'Rule 3', 'Rule 3 +\nDW 0.4', 'v2 score\n>= 0.6', 'v2 score\n>= 0.7']
def ch_methods(ax):
    m = ME.set_index('method').loc[MSEL]; x = np.arange(len(m)); col = [V2 if 'v2' in k else GREY for k in MSEL]
    b = ax.bar(x, m.precision * 100, color=col, width=.62)
    for i, (bb, (_, r)) in enumerate(zip(b, m.iterrows())):
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1.5, '%s\n%d/%d' % (pct(r.precision), r.TP, r.flagged), ha='center', va='bottom', fontsize=8, color=INK)
    ax.axhline(80, color=BAD, lw=1, ls='--'); ax.text(-.45, 81, '80% target', color=BAD, fontsize=8, ha='left', va='bottom')
    ax.set_xticks(x, MLAB, fontsize=8); ax.set_ylim(0, 118); ax.set_ylabel('Precision (%)'); ax.set_title('Precision: lead\'s thresholds vs v2', loc='left', fontsize=11, weight='bold')
    ax.text(1, 50, 'only 2 sites', ha='center', fontsize=8, color='white', weight='bold')
def ch_sweep(ax):
    ax.plot(SW.threshold, SW.precision * 100, color=V2, lw=2, marker='o', ms=4, label='Precision')
    ax.fill_between(SW.threshold, SW.ci_low * 100, SW.ci_high * 100, color=V2, alpha=.12, lw=0, label='95% range')
    ax.plot(SW.threshold, SW.recall * 100, color=WARN, lw=2, marker='s', ms=4, label='Real sites found (recall)')
    ax.axhline(80, color=BAD, lw=1, ls='--'); ax.axvline(.7, color=MUTED, lw=1, ls=':')
    ax.annotate('0.7 -> 85% precision\n(17 of 20)', xy=(.7, 85), xytext=(.47, 96), fontsize=8, arrowprops=dict(arrowstyle='->', color=INK))
    ax.set_xlabel('v2 score cut'); ax.set_ylabel('%'); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=7.5, loc='lower left')
    ax.set_title('Threshold sweep (precision vs recall)', loc='left', fontsize=11, weight='bold')
def ch_village(ax):
    vs = ['Edavaka', 'Purakkadi', 'Muttil South']; x = np.arange(3); w = .36
    for k, (tier, colr) in enumerate((('A >=0.7', V2), ('B 0.6-0.7', '#93c5fd'))):
        s = PV[PV.tier == tier].set_index('village').loc[vs]
        b = ax.bar(x + (k - .5) * w, s.precision * 100, w, color=colr, label='Tier A (>= 0.7)' if k == 0 else 'Tier B (0.6-0.7)')
        for bb, (_, r) in zip(b, s.iterrows()): ax.text(bb.get_x() + w / 2, bb.get_height() + 1.5, '%s\n%d/%d' % (pct(r.precision), r.TP, r.flagged), ha='center', fontsize=7.5)
    ax.axhline(80, color=BAD, lw=1, ls='--'); ax.set_xticks(x, vs); ax.set_ylim(0, 120); ax.set_ylabel('Precision (%)')
    ax.legend(frameon=False, fontsize=7.5, loc='upper right', ncol=2); ax.set_title('Per village (model never saw that village)', loc='left', fontsize=11, weight='bold')
def ch_stab(ax):
    data = [ST[ST.scheme == 'village']['prec_0.7'] * 100, ST[ST.scheme == 'block']['prec_0.7'] * 100]
    for i, d in enumerate(data):
        ax.scatter(np.full(len(d), i) + np.linspace(-.12, .12, len(d)), d, color=V2, s=22, zorder=3)
        ax.plot([i - .2, i + .2], [d.mean()] * 2, color=INK, lw=2); ax.text(i + .25, d.mean(), 'mean %d%%\nrange %d-%d%%' % (round(d.mean()), round(d.min()), round(d.max())), va='center', fontsize=8)
    ax.axhline(80, color=BAD, lw=1, ls='--'); ax.set_xticks([0, 1], ['Hold out 1 village', 'Hold out 1 km blocks']); ax.set_xlim(-.5, 1.9); ax.set_ylim(60, 100)
    ax.set_ylabel('Tier A precision (%)'); ax.set_title('Stability: 10 seeds x 2 splits', loc='left', fontsize=11, weight='bold')
def ch_ablation(ax):
    y = np.arange(len(AB))[::-1]; col = [V2 if 'current' in f or 'Full (' in f else GREY for f in AB.features]
    b = ax.barh(y, AB['@0.7 precision'] * 100, color=col, height=.55)
    for bb, (_, r) in zip(b, AB.iterrows()): ax.text(bb.get_width() + 1, bb.get_y() + .27, '%s  (%d sites)' % (pct(r['@0.7 precision']), r['@0.7 flagged']), va='center', fontsize=8)
    ax.set_yticks(y, ['DW only', 'DW + Sentinel-2', 'DW + S2 + radar', 'All 40 (current)', 'All minus radar']); ax.set_xlim(0, 115); ax.axvline(80, color=BAD, lw=1, ls='--')
    ax.set_xlabel('Tier A precision (%)'); ax.set_title('Which features help', loc='left', fontsize=11, weight='bold')
def ch_dw(ax):
    for lab, colr in (('NO', GREY), ('NEW', V2), ('CLEARED', WARN)):
        ax.hist(D[D.label == lab].now, bins=np.arange(.1, .58, .025), histtype='step', lw=2, color=colr, density=True, label={'NO': 'No change (274)', 'NEW': 'New building (100)', 'CLEARED': 'Cleared site (26)'}[lab])
    for t in (.4, .5): ax.axvline(t, color=BAD, ls='--', lw=1); ax.text(t + .005, ax.get_ylim()[1] * .9, str(t), color=BAD, fontsize=8)
    ax.set_xlabel('DW built probability (2025)'); ax.set_ylabel('share of patches'); ax.legend(frameon=False, fontsize=7.5)
    ax.set_title('Why 0.4 / 0.5 fail: same DW level for real & false', loc='left', fontsize=11, weight='bold')
def ch_labels(ax):
    c = ALL.label.value_counts().reindex(['NEW', 'CLEARED', 'NO', 'UNSURE', 'SAME_PHOTO'])
    cols = [V2, WARN, GREY, '#e5e7eb', '#e5e7eb']; b = ax.barh(np.arange(5)[::-1], c.values, color=cols, height=.6)
    for bb, v in zip(b, c.values): ax.text(bb.get_width() + 4, bb.get_y() + .3, str(v), va='center', fontsize=8.5)
    ax.set_yticks(np.arange(5)[::-1], ['New building', 'Cleared site', 'No change', 'Unsure (dropped)', 'Same photo (dropped)']); ax.set_xlim(0, 320)
    ax.set_title('524 candidates, photo-labelled', loc='left', fontsize=11, weight='bold')
def ch_short(ax):
    vs = ['Sulthanbathery', 'Purakkadi', 'Edavaka', 'Muttil South', 'Kunnathidavaka']
    a = [int(((SL.village == v) & (SL.score >= .7)).sum()) for v in vs]; bb_ = [int(((SL.village == v) & (SL.score >= .6) & (SL.score < .7)).sum()) for v in vs]
    y = np.arange(5)[::-1]; ax.barh(y, a, color=V2, height=.6, label='Tier A (~85%)'); ax.barh(y, bb_, left=a, color='#93c5fd', height=.6, label='Tier B (~72%)')
    for yi, ai, bi in zip(y, a, bb_): ax.text(ai + bi + .4, yi, '%d A + %d B' % (ai, bi), va='center', fontsize=8)
    ax.set_yticks(y, vs); ax.set_xlim(0, 34); ax.legend(frameon=False, fontsize=7.5, loc='lower right'); ax.set_xlabel('sites')
    ax.set_title('2025 -> 2026 shortlist (all 5 villages)', loc='left', fontsize=11, weight='bold')

STEPS = [('1  Dry-season composites', 'Jan-Mar: DW probs, S2 (Cloud Score+),\nS1 radar, 10 m grid'),
         ('2  Wide candidate net', 'built < 0.35 at start, rise >= 0.10,\npatch >= 3 px'),
         ('3  40 Kerala features', 'DW rise per month, contrast, roof\nbrightness, laterite redness, NDVI,\nradar, slope, old buildings'),
         ('4  Random-forest score', '500 trees, trained on 400\nphoto-checked patches'),
         ('5  Tiers', 'A: score >= 0.7 (~85%)\nB: 0.6-0.7 (~72%)'),
         ('6  Photo check', 'Confirm tier A, then B,\nin Google Earth Pro')]
def diagram(ax, small=False):
    ax.axis('off'); ax.set_xlim(0, 6); ax.set_ylim(0, 1)
    for i, (h, b) in enumerate(STEPS):
        hi = i >= 3
        ax.add_patch(FancyBboxPatch((i + .06, .08), .82, .84, boxstyle='round,pad=0.02,rounding_size=0.06', fc='#e7f1fb' if hi else '#f3f4f6', ec=V2 if hi else '#9ca3af', lw=1.3))
        ax.text(i + .47, .78, h, ha='center', va='center', fontsize=8.5 if small else 10, weight='bold', color=INK, wrap=True)
        ax.text(i + .47, .42, b, ha='center', va='center', fontsize=6.8 if small else 8.2, color='#374151', linespacing=1.35)
        if i < 5: ax.annotate('', xy=(i + 1.06, .5), xytext=(i + .9, .5), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.3))

# ---------------- photo chips ----------------
loc = threading.local()
def sess():
    if not hasattr(loc, 's'): loc.s = requests.Session(); loc.s.headers['User-Agent'] = 'geo-research-client'
    return loc.s
Z, NT = 18, 2
def txy(la, lo): n = 2 ** Z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
def tile(rid, x, y):
    p = os.path.join(TD, '%s_%d_%d.jpg' % (rid, x, y))
    if os.path.exists(p): return Image.open(p).convert('RGB')
    for _ in range(3):
        try:
            r = sess().get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d' % (rid, Z, y, x), timeout=60)
            if r.ok and r.content[:2] in (b'\xff\xd8', b'\x89P'):
                im = Image.open(io.BytesIO(r.content)).convert('RGB'); im.save(p, quality=90); return im
        except Exception: pass
    return Image.new('RGB', (256, 256), (40, 40, 40))
GEO = {}
for fn in ('cand_2023_2025.geojson', 'cand_2025_2026.geojson'):
    for f in json.load(open(os.path.join(OUT, fn)))['features']: GEO.setdefault(f['properties']['id'], []).append(f['geometry']['coordinates'][0])
def chip(rid, cid, lat, lon):
    fx, fy = txy(lat, lon); x0, y0 = int(fx - NT / 2 + .5), int(fy - NT / 2 + .5); im = Image.new('RGB', (256 * NT, 256 * NT))
    for dx in range(NT):
        for dy in range(NT): im.paste(tile(rid, x0 + dx, y0 + dy), (dx * 256, dy * 256))
    d = ImageDraw.Draw(im)
    for ring in GEO[cid]: d.polygon([((txy(a, o_)[0] - x0) * 256, (txy(a, o_)[1] - y0) * 256) for o_, a in ring], outline=(255, 220, 0), width=3)
    return np.asarray(im)
NAME = {'NEW': 'NEW BUILDING', 'CLEARED': 'CLEARED SITE', 'NO': 'NO CHANGE (false alarm)'}
def gallery(pdf, title, sub, rows, before='49999', after='58924', lab_b='2022/23', lab_a='2025', verdict=True):
    """rows: DataFrame with id, lat, lon, label?, score, extra -> pages of 6 pairs (3 x 2)"""
    with ThreadPoolExecutor(8) as ex:
        chips = list(ex.map(lambda r: (chip(before, r.id, r.lat, r.lon), chip(after, r.id, r.lat, r.lon)), rows.itertuples()))
    n = len(rows); pages = max(1, math.ceil(n / 6))
    for p in range(pages):
        f = page(title + ('  (%d/%d)' % (p + 1, pages) if pages > 1 else ''), sub)
        for j in range(6):
            k = p * 6 + j
            if k >= n: break
            r = rows.iloc[k]; cx, cy = .05 + (j % 2) * .48, .625 - (j // 2) * .292
            for s, (img, lab) in enumerate(((chips[k][0], lab_b), (chips[k][1], lab_a))):
                ax = f.add_axes([cx + s * .205, cy, .2, .245]); ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
                ax.set_xlabel(lab, fontsize=7.5, color=MUTED, labelpad=2)
                if verdict:
                    c = GOOD if r.label in ('NEW', 'CLEARED') else BAD
                    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(c); sp.set_linewidth(2.2)
            head = '%s   score %.2f' % (r.id, r.score)
            f.text(cx, cy + .268, head, fontsize=8.5, weight='bold', color=INK)
            if verdict: f.text(cx, cy + .25, ('CORRECT: ' if r.label in ('NEW', 'CLEARED') else 'WRONG: ') + NAME[r.label] + '   DW built %.2f' % r.now, fontsize=7.5, color=GOOD if r.label in ('NEW', 'CLEARED') else BAD)
            else: f.text(cx, cy + .25, '%s   DW built %.2f   latest photo %s' % (r.village, r.now, r.get('latest_photo', '-')), fontsize=7.5, color=MUTED)
        f.text(.04, .006, 'Yellow outline = detected patch.  Green frame = correct (new building or cleared site in the photos).  Red frame = no change in the photos.' if verdict
               else 'Yellow outline = detected patch. No photo after Jan 2026 exists yet, so these are still to be checked.', fontsize=8, color=MUTED)
        pdf.savefig(f); plt.close(f)

# ---------------- summary dashboard (PNG + PDF page 1) ----------------
def summary():
    f = plt.figure(figsize=(16.5, 11.7)); f.text(.03, .965, 'Wayanad new-building detection: v2 pipeline full test', fontsize=21, weight='bold', color=INK)
    f.text(.03, .94, 'Back-test on real Wayback photos (2022/23 vs 2025), 400 labelled patches in Edavaka, Purakkadi, Muttil South. Every score is from a model that never saw that village.', fontsize=10.5, color=MUTED)
    kp = [('85%', 'v2 precision at score 0.7\n(17 of 20 correct)', V2), ('28%', 'DW built >= 0.4 precision\n(17 of 60 correct)', BAD), ('79-95%', 'tier A precision across\n20 reruns', V2), ('16 + 61', '2025-26 sites: tier A + B\n(all 5 villages)', INK)]
    for i, (big, sm, c) in enumerate(kp):
        x = .03 + i * .243; f.patches.append(FancyBboxPatch((x, .815), .225, .1, boxstyle='round,pad=0.005,rounding_size=0.01', transform=f.transFigure, fc='#f9fafb', ec='#e5e7eb'))
        f.text(x + .012, .875, big, fontsize=24, weight='bold', color=c); f.text(x + .012, .825, sm, fontsize=9.5, color='#374151')
    diagram(f.add_axes([.03, .66, .94, .14]), small=True)
    ch_methods(f.add_axes([.05, .37, .27, .24])); ch_sweep(f.add_axes([.38, .37, .27, .24])); ch_village(f.add_axes([.71, .37, .26, .24]))
    ch_stab(f.add_axes([.05, .06, .2, .24])); ch_ablation(f.add_axes([.38, .06, .2, .24])); ch_short(f.add_axes([.71, .06, .2, .24]))
    f.text(.03, .012, 'Limits: tier A has only 20 sites (95% range 64-95%); one labeller; Kunnathidavaka and Sulthanbathery had no usable photo pair; 2025-26 sites not yet checkable (no post-Jan-2026 photo).', fontsize=9, color=MUTED)
    f.savefig(os.path.join(RD, 'v2_summary.png'), dpi=150); return f

with PdfPages(os.path.join(RD, 'v2_full_report.pdf')) as pdf:
    f = summary(); pdf.savefig(f); plt.close(f)
    # pipeline + data
    f = page('1. The v2 pipeline', 'Precision comes from ranking candidates with a trained score, not from one DW threshold.')
    diagram(f.add_axes([.04, .6, .92, .27])); ch_labels(f.add_axes([.12, .1, .32, .38])); ch_dw(f.add_axes([.56, .1, .38, .38])); pdf.savefig(f); plt.close(f)
    # methods
    f = page('2. All methods on the same 400 patches', 'Correct = a new building or a cleared building site in the photos.')
    ch_methods(f.add_axes([.06, .48, .88, .38]))
    m = ME.copy(); m['precision'] = m.precision.map(pct); m['95% range'] = [('%s-%s' % (pct(a), pct(b))) for a, b in zip(ME.ci_low, ME.ci_high)]; m['recall'] = ME.recall.map(pct)
    table(f.add_axes([.04, .03, .92, .38]), m[['method', 'flagged', 'TP', 'FP', 'precision', '95% range', 'recall']].rename(columns={'TP': 'correct', 'FP': 'wrong', 'recall': 'real sites found'}),
          col_w=[.3, .1, .1, .1, .12, .14, .14], bold_row=[9]); pdf.savefig(f); plt.close(f)
    # sweep
    f = page('3. Threshold sweep', '0.7 is the lowest cut that clears 80% precision.')
    ch_sweep(f.add_axes([.06, .5, .88, .36])); s = SW.copy()
    for c in ('precision', 'recall'): s[c] = s[c].map(pct)
    s['95% range'] = ['%s-%s' % (pct(a), pct(b)) for a, b in zip(SW.ci_low, SW.ci_high)]
    table(f.add_axes([.1, .02, .8, .4]), s[['threshold', 'flagged', 'TP', 'FP', 'precision', '95% range', 'recall']].rename(columns={'TP': 'correct', 'FP': 'wrong', 'recall': 'real sites found'}),
          bold_row=[8], fs=8); pdf.savefig(f); plt.close(f)
    # village + stability
    f = page('4. Per village and stability', 'Each village scored by a model trained only on the other two; then 10 seeds x 2 data splits.')
    ch_village(f.add_axes([.06, .52, .42, .34])); ch_stab(f.add_axes([.58, .52, .36, .34])); p = PV.copy(); p['precision'] = p.precision.map(pct); p['recall'] = PV.recall.map(pct)
    table(f.add_axes([.04, .04, .5, .38]), p[['village', 'tier', 'flagged', 'TP', 'FP', 'precision', 'recall']].rename(columns={'TP': 'correct', 'FP': 'wrong'}), fs=8)
    g = ST.groupby('scheme').agg(AP=('AP', 'mean'), p7=('prec_0.7', 'mean'), p7lo=('prec_0.7', 'min'), p7hi=('prec_0.7', 'max'), n7=('n_0.7', 'mean'), p6=('prec_0.6', 'mean')).reset_index()
    g = pd.DataFrame({'split': ['hold out 1 km blocks', 'hold out 1 village'], 'tier A prec.': g.p7.map(pct), 'range': ['%s-%s' % (pct(a), pct(b)) for a, b in zip(g.p7lo, g.p7hi)],
                      'sites at 0.7': g.n7.round(1), 'A+B prec.': g.p6.map(pct), 'avg precision (AP)': g.AP.round(3)})
    table(f.add_axes([.58, .2, .38, .2]), g, fs=8); pdf.savefig(f); plt.close(f)
    # ablation
    f = page('5. Which feature groups help', 'Same model, same splits, only the feature list changes.')
    ch_ablation(f.add_axes([.2, .5, .7, .36])); a = AB.copy()
    for c in ('@0.7 precision', '@0.7 recall', '@0.6 precision', '@0.6 recall'): a[c] = a[c].map(pct)
    table(f.add_axes([.04, .05, .92, .35]), a, fs=8, bold_row=[3]); pdf.savefig(f); plt.close(f)
    # 2025-26
    f = page('6. 2025 -> 2026 run on all 5 villages', 'Trained model applied to 899 new candidates; 77 kept.')
    ch_short(f.add_axes([.12, .52, .5, .34]))
    t = SL[SL.score >= .7].merge(LP, on=['id', 'village'], how='left')[['id', 'village', 'score', 'now', 'rise', 'px', 'latest_photo']].round(2)
    table(f.add_axes([.04, .03, .92, .42]), t.rename(columns={'now': 'DW built', 'px': 'pixels', 'latest_photo': 'newest Wayback photo'}), fs=7.5); pdf.savefig(f); plt.close(f)
    # galleries
    q = lambda m: D[m].sort_values('score', ascending=False)
    gallery(pdf, '7. Photo check: v2 tier A (score >= 0.7)', '20 sites: 17 correct, 3 wrong. Left = before (2022/23), right = after (2025).', q(D.score >= .7))
    gallery(pdf, '8. Photo check: v2 tier B (0.6 - 0.7)', '34 sites: 22 correct, 12 wrong.', q((D.score >= .6) & (D.score < .7)))
    gallery(pdf, '9. Photo check: DW built >= 0.4 (lead\'s threshold)', '60 sites: 17 correct, 43 wrong.', q(D.now >= .4).sort_values('now', ascending=False))
    gallery(pdf, '10. Photo check: Rule 3 + DW built >= 0.4', '13 sites: 6 correct, 7 wrong.', q(r3 & (D.now >= .4)))
    gallery(pdf, '11. Real sites v2 missed (lowest scores)', '12 new buildings with the lowest v2 score: why recall is low.', D[D.label == 'NEW'].sort_values('score').head(12))
    sh = SL[SL.score >= .7].merge(LP, on=['id', 'village'], how='left'); sh['now'] = sh['now']
    gallery(pdf, '12. 2025 -> 2026 tier A sites (to check)', 'Left = 2025 release, right = newest release (Nov 2026). Most still show the same 2025 photo.', sh,
            before='58924', after='3692', lab_b='2025 release', lab_a='Nov 2026 release', verdict=False)
print('done', RD)
