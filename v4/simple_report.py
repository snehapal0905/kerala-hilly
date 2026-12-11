"""Simple, complete report -> Desktop/Hilly_RF21_Simple_Report.pdf
Data, 21 features, pipeline, testing method, results (RF5 vs RF-21 at 0.5 / 0.7), maps, every flagged patch with before/after photos."""
import os, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP, FancyBboxPatch
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import shape
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RImage, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
import maps as MPS
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report'); FD = os.path.join(R, 'simple'); os.makedirs(FD, exist_ok=True)
OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Hilly_RF21_Simple_Report.pdf')
CH = os.path.join(H, 'hill', 'outputs', 'chips')
F = pd.read_csv(os.path.join(R, 'all_flags.csv'))
E = pd.read_csv(os.path.join(R, 'hill_eval.csv')).set_index('Method')
S = pd.read_csv(os.path.join(R, 'hill_scored_sample.csv')); yh = S.y.astype(int).values
HH = pd.read_csv(os.path.join(R, 'h2h.csv'))
P = pd.read_csv(os.path.join(R, 'hill_preds.csv'))
VP = {f['properties']['name']: f['properties'] for f in json.load(open(os.path.join(H, 'hill/data/villages.geojson')))['features']}
VILL = ['Maranalloor', 'Puthoor', 'Velloor', 'Thirumittacode', 'Pilakkad']
GRN, RED, GRY, BLUE, ORG = '#1a9850', '#d6262f', '#8c8c8c', '#1f5fbf', '#e08a00'
VC = {'REAL': GRN, 'NOT REAL': RED, 'UNSURE': GRY}
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold'})
def save(fig, n): p = os.path.join(FD, n); fig.tight_layout(); fig.savefig(p, dpi=180); plt.close(fig); return p
pct = lambda v: '-' if pd.isna(v) else f'{v:.0%}'
# ------------------------------------------------------------------ figures
def flow():
    st = [('1. Satellite data', 'Dynamic World, Sentinel-2,\nSentinel-1, Open Buildings, DEM\n(Google Earth Engine, 10 m)'),
          ('2. Compare periods', 'Nov 2024-Mar 2025  vs\nNov 2025-Mar 2026\n(same month to same month)'),
          ('3. Candidate patches', 'Pixels where Dynamic World\n"built" rose by 0.10 or more\n-> 840 patches in 5 villages'),
          ('4. 21 features', 'Per patch: built change, trees,\nbrightness, NDVI, bare soil,\nradar, old buildings, slope'),
          ('5. RF-21 model', 'Random Forest, 500 trees x 5,\ntrained on 680 checked patches\nfrom 15 earlier villages'),
          ('6. Score + flag', 'Score 0 to 1 for every patch\nFlag if score >= 0.5\n(or >= 0.7 for a short list)'),
          ('7. Check on photos', 'Esri before (~Feb 2025) and\nafter (~Apr 2026) photos\nREAL / NOT REAL / UNSURE')]
    fig, ax = plt.subplots(figsize=(7.6, 5.0)); ax.axis('off'); ax.set_xlim(0, 3); ax.set_ylim(0, 3)
    pos = [(.5, 2.5), (1.5, 2.5), (2.5, 2.5), (2.5, 1.5), (1.5, 1.5), (.5, 1.5), (1.5, .5)]
    for (t, d), (x, y) in zip(st, pos):
        ax.add_patch(FancyBboxPatch((x - .45, y - .36), .9, .72, boxstyle='round,pad=0.02', fc='#eef3fb', ec='#5b7fbf', lw=1))
        ax.text(x, y + .22, t, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#12357a'); ax.text(x, y - .08, d, ha='center', va='center', fontsize=6.8)
    for (x0, y0), (x1, y1) in zip(pos[:-1], pos[1:]):
        dx, dy = x1 - x0, y1 - y0; sx = x0 + .46 * np.sign(dx) if dx else x0; sy = y0 - .37 if dy < 0 and not dx else y0
        ex = x1 - .46 * np.sign(dx) if dx else x1; ey = y1 + .37 if dy < 0 and not dx else y1
        if dx and dy: sx, sy, ex, ey = x0, y0 - .37, x1, y1 + .37
        ax.annotate('', (ex, ey), (sx, sy), arrowprops=dict(arrowstyle='->', color='#5b7fbf', lw=1.4))
    return save(fig, 'flow.png')
def bars():
    D = [('RF5\n(current)', 57, 39), ('RF-21 >= 0.5\n(new)', 120, 87), ('RF-21 >= 0.7\n(new, strict)', 37, 29)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0)); x = np.arange(len(D))
    real = [d[2] for d in D]; tot = [d[1] for d in D]
    ax.bar(x, real, color=GRN, label='real change'); ax.bar(x, [t - r for t, r in zip(tot, real)], bottom=real, color='#f2b8b8', label='not real or unsure')
    for i, (n, t, r) in enumerate(D): ax.text(i, t + 2, f'{r} real of {t}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([d[0] for d in D]); ax.set_ylabel('flagged patches'); ax.set_ylim(0, 140); ax.legend(fontsize=7.5)
    ax.set_title('All 840 hilly candidates: how many flags were real'); return save(fig, 'bars.png')
def vmap(v):
    g = [x for x in MPS.V if x['name'] == v][0]['g']; b = g.bounds; pad = .004
    lon0, lat0, lon1, lat1 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad; span = max(lon1 - lon0, lat1 - lat0); z = 15 if span < .05 else 14
    fig, ax = plt.subplots(figsize=(6.6, 6.6), dpi=160); MPS.basemap(ax, lon0, lat0, lon1, lat1, z, VP[v]['after_rid'])
    for p in MPS.polys(g): ax.plot(*np.asarray(p.exterior.coords).T, color='yellow', lw=1.3)
    G = {f['properties']['id']: shape(f['geometry']) for f in json.load(open(os.path.join(H, 'hill/outputs/cands.geojson')))['features']}
    for r in F[F.village == v].itertuples():
        c = G[r.id].centroid; m = 'o' if r.rf21 >= .5 and r.rf5_deployed >= .5 else ('s' if r.rf21 >= .5 else '^')
        ax.plot(c.x, c.y, marker=m, ms=8, mfc='none', mec=VC[r.verdict], mew=1.8)
    hs = [Line2D([], [], marker='o', ls='', mfc='none', mec='w', ms=8, label='flagged by both'), Line2D([], [], marker='s', ls='', mfc='none', mec='w', ms=8, label='RF-21 only'),
          Line2D([], [], marker='^', ls='', mfc='none', mec='w', ms=8, label='RF5 only')] + [Line2D([], [], color=c, lw=3, label=k.lower()) for k, c in VC.items()]
    lg = ax.legend(handles=hs, loc='lower right', fontsize=6.5, facecolor='#333333', labelcolor='white', framealpha=.85)
    ax.set_title(f"{v} ({VP[v]['district']}), photo {VP[v]['after_date'][:7]}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    return save(fig, f'map_{v}.png')
try: FONT = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 20); FS = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
except Exception: FONT = FS = ImageFont.load_default()
def tile(r):
    p = os.path.join(FD, 'tiles'); os.makedirs(p, exist_ok=True); out = os.path.join(p, f'{r.id}.jpg')
    W = 820; im = Image.new('RGB', (W, 470), 'white'); d = ImageDraw.Draw(im)
    col = {'REAL': (26, 152, 80), 'NOT REAL': (214, 38, 47), 'UNSURE': (140, 140, 140)}[r.verdict]
    d.rectangle([0, 0, W, 34], fill=col)
    by = 'Both models' if (r.rf21 >= .5 and r.rf5_deployed >= .5) else ('RF-21 only' if r.rf21 >= .5 else 'RF5 only')
    d.text((8, 6), f'{r.id}   {r.verdict}: {r.label}', fill='white', font=FONT); d.text((W - 8, 8), by, fill='white', font=FS, anchor='ra')
    for i, s in enumerate('ba'): im.paste(Image.open(os.path.join(CH, f'{r.id}_{s}.jpg')).resize((400, 400)), (i * 420, 38))
    d.text((8, 442), f'Before ~Feb 2025 | After ~Apr 2026     RF-21 score {r.rf21:.2f}     RF5 score {r.rf5_deployed:.2f}     size {r.px} px ({r.px * 100 / 10000:.2f} ha)', fill='black', font=FS)
    im.save(out, quality=85); return out
# ------------------------------------------------------------------ pdf
ss = getSampleStyleSheet()
B = ParagraphStyle('b', parent=ss['BodyText'], fontSize=9.6, leading=13.2, spaceAfter=3)
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=16, textColor=colors.HexColor('#12357a'), spaceAfter=6)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=12.5, textColor=colors.HexColor('#12357a'), spaceBefore=6, spaceAfter=4)
H3 = ParagraphStyle('h3', parent=ss['Heading3'], fontSize=10.5, textColor=colors.HexColor('#12357a'), spaceBefore=4, spaceAfter=2)
SM = ParagraphStyle('sm', parent=B, fontSize=8, leading=10, spaceAfter=0)
CAP = ParagraphStyle('cap', parent=B, fontSize=8, leading=10.2, textColor=colors.HexColor('#555555'), spaceAfter=6)
BOX = ParagraphStyle('box', parent=B, backColor=colors.HexColor('#eef3fb'), borderColor=colors.HexColor('#9db4dc'), borderWidth=.6, borderPadding=7, spaceBefore=4, spaceAfter=12, fontSize=10, leading=14)
HL = colors.HexColor('#fff1d6'); HD = colors.HexColor('#dfe8f7')
Pp = lambda s: Paragraph(s, B)
def T(rows, cols, w, hl=(), fs=SM):
    data = [[Paragraph(f'<b>{c}</b>', fs) for c in cols]] + [[Paragraph(str(v), fs) for v in r] for r in rows]
    t = Table(data, colWidths=[x * mm for x in w], repeatRows=1)
    st = [('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#b8c2e0')), ('BACKGROUND', (0, 0), (-1, 0), HD), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
          ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]
    for i in hl: st.append(('BACKGROUND', (0, i + 1), (-1, i + 1), HL))
    t.setStyle(TableStyle(st)); return t
def IMG(p, w):
    im = Image.open(p); return RImage(p, w * mm, w * im.size[1] / im.size[0] * mm)
def row(m):
    r = E.loc[m]; return [int(r.Flagged), int(r.TP), int(r.FP), int(r.FN), int(r.TN), pct(r.Precision), pct(r.Recall), f'{(r.TP + r.TN) / 232:.0%}']
def flagstats(col, t):
    f = F[F[col] >= t]; k = f[f.verdict != 'UNSURE']; return len(f), int((k.verdict == 'REAL').sum()), int((k.verdict == 'NOT REAL').sum()), int((f.verdict == 'UNSURE').sum()), (k.verdict == 'REAL').mean()
def build():
    s = []
    f_flow, f_bars = flow(), bars()
    # ---------------- page 1
    s += [Paragraph('New construction detection 2025 to 2026: RF-21 model on 5 hilly villages', H1),
          Pp('<b>Villages:</b> Maranalloor (Thiruvananthapuram), Puthoor (Kannur), Pilakkad (Thrissur), Velloor (Kottayam), Thirumittacode (Palakkad).<br/>'
             '<b>Question:</b> where was land newly built on or cleared between early 2025 and early 2026?<br/><b>Report date:</b> 7 Dec 2026.'), Spacer(1, 8)]
    a5, a7 = flagstats('rf21', .5), flagstats('rf21', .7); r5 = flagstats('rf5_deployed', .5)
    s += [Paragraph(f'<b>Result in short</b><br/>'
                    f'The new model <b>RF-21</b> flagged {a5[0]} of the 840 candidate patches at threshold 0.5. <b>{a5[1]} were real</b> new buildings or cleared land (precision {a5[4]:.0%}).<br/>'
                    f'The current model <b>RF5</b> flagged {r5[0]} patches and {r5[1]} were real (precision {r5[4]:.0%}).<br/>'
                    f'So RF-21 finds <b>more than twice as many real changes</b> at the same precision.<br/>'
                    f'At threshold 0.7, RF-21 gives a short list of {a7[0]} flags with {a7[1]} real (precision {a7[4]:.0%}).', BOX)]
    s += [Paragraph('Random test: 232 randomly picked patches checked on photos (49 had real change)', H3),
          T([['RF5 (current)', '0.5'] + row('RF5 deployed (Test 1 labels) >= 0.5'), ['RF5 (current)', '0.7'] + row('RF5 deployed (Test 1 labels) >= 0.7'),
             ['<b>RF-21 (new)</b>', '<b>0.5</b>'] + row('RF-21 (recommended) >= 0.5'), ['<b>RF-21 (new)</b>', '<b>0.7</b>'] + row('RF-21 (recommended) >= 0.7')],
            ['Model', 'Threshold', 'Flagged', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'Accuracy'], [30, 18, 16, 12, 12, 12, 13, 19, 17, 19], hl=[2, 3]),
          Paragraph('This test tells how many of ALL real changes each model finds (recall), because the 232 patches were picked at random, not by any model.', CAP),
          Paragraph('Every flag checked: all 840 candidates scored, every flagged patch checked on photos', H3),
          T([['RF5 (current)', '0.5', r5[0], r5[1], r5[2], r5[3], pct(r5[4])], ['<b>RF-21 (new)</b>', '<b>0.5</b>', a5[0], a5[1], a5[2], a5[3], f'<b>{a5[4]:.0%}</b>'],
             ['<b>RF-21 (new)</b>', '<b>0.7</b>', a7[0], a7[1], a7[2], a7[3], f'<b>{a7[4]:.0%}</b>']],
            ['Model', 'Threshold', 'Flagged', 'Real change', 'Not real', 'Unsure', 'Precision'], [32, 20, 22, 26, 22, 20, 24], hl=[1, 2]),
          Paragraph('Precision leaves out the unsure patches (mostly haze in the 2026 photo).', CAP), IMG(f_bars, 120)]
    # ---------------- glossary
    s += [PageBreak(), Paragraph('1. Words used in this report', H2),
          T([['Candidate patch', 'A group of 10 m pixels where the satellite "built" score went up. These are the places the model looks at.'],
             ['Score', 'A number from 0 to 1 given by the model. Higher = more likely real construction or clearing.'],
             ['Threshold', 'The cut-off. If the score is at or above it, the patch is flagged. 0.5 = normal list. 0.7 = strict, shorter list.'],
             ['REAL change', 'On the photos: a NEW building / construction, or land CLEARED (trees removed, plot levelled, earth filled).'],
             ['NOT REAL', 'No change, or only crops, a quarry, tree cutting without clearing, or a roof repaint.'],
             ['TP (true positive)', 'Flagged and real change.'], ['FP (false positive)', 'Flagged but no real change.'],
             ['FN (false negative)', 'Real change but not flagged (missed).'], ['TN (true negative)', 'No change and not flagged.'],
             ['Precision', 'TP / flagged. Out of the flags, how many were right.'], ['Recall', 'TP / all real changes. Out of all real changes, how many were found.'],
             ['Accuracy', '(TP + TN) / all checked. Looks high for every model because most patches have no change, so precision and recall matter more.']],
            ['Term', 'Meaning'], [38, 142])]
    # ---------------- data
    s += [Paragraph('2. Data used', H2),
          T([['Dynamic World V1', 'Google + WRI', '10 m, every Sentinel-2 pass', 'Per-pixel AI scores for built, trees, crops, bare and others', '8 features'],
             ['Sentinel-2 SR Harmonized', 'ESA (Copernicus)', '10-20 m, ~5 days', 'Optical photo: blue, green, red, near-infrared, short-wave infrared', '6 features'],
             ['Cloud Score+', 'Google', 'per Sentinel-2 image', 'Marks cloudy pixels so they are removed', 'cloud mask'],
             ['Sentinel-1 GRD', 'ESA (Copernicus)', '10 m, ~12 days', 'Radar (VV, VH). Sees through clouds. Walls and roofs return strong signal', '4 features'],
             ['Open Buildings v3 + Temporal 2023', 'Google', 'building footprints', 'Buildings that already existed before 2025', '2 features'],
             ['Copernicus GLO-30 DEM', 'ESA', '30 m', 'Ground height, used for slope', '1 feature'],
             ['Census village boundaries', 'Census of India', 'polygons', 'Village outlines', 'area'],
             ['Esri World Imagery Wayback', 'Esri', '~0.3-0.6 m', 'Before photo ~Feb 2025, after photo ~Apr/May 2026', 'checking only (not in model)']],
            ['Dataset', 'From', 'Detail', 'What it gives', 'Used as'], [36, 24, 30, 64, 26]),
          Paragraph('All satellite data was processed in Google Earth Engine. Periods compared: <b>Nov 2024 to Mar 2025</b> (before) and <b>Nov 2025 to Mar 2026</b> (after), month by month (Nov with Nov, Dec with Dec ...), so season does not look like change.', CAP)]
    # ---------------- features
    s += [PageBreak(), Paragraph('3. The 21 features (one value per patch)', H2),
          T([['1', 'base *', 'Dynamic World', 'Built score before (Nov 2024-Mar 2025)'], ['2', 'now', 'Dynamic World', 'Built score after (Nov 2025-Mar 2026)'],
             ['3', 'drise', 'Dynamic World', 'How much the built score rose, minus the normal rise of the whole village'], ['4', 'nrise', 'Dynamic World', 'Share of months in which built rose (0 to 1)'],
             ['5', 'jfm_n', 'Dynamic World', 'How many clear months in Jan-Mar'], ['6', 'feb *', 'Dynamic World', 'Built rise in February only (clearest month)'],
             ['7', 'dtrees', 'Dynamic World', 'Change in tree score (negative = trees lost)'], ['8', 'lpx', 'Dynamic World', 'Patch size (log of pixel count)'],
             ['9', 'd_ndvi', 'Sentinel-2', 'Change in greenness (NDVI). Falls when vegetation is removed'], ['10', 'd_ndbi', 'Sentinel-2', 'Change in built-up index (NDBI)'],
             ['11', 'd_bsi', 'Sentinel-2', 'Change in bare soil index (BSI)'], ['12', 'd_bright *', 'Sentinel-2', 'Change in brightness. New roofs and concrete are bright'],
             ['13', 'ndvi1', 'Sentinel-2', 'Greenness after'], ['14', 'bsi1', 'Sentinel-2', 'Bare soil after'],
             ['15', 'd_vv *', 'Sentinel-1 radar', 'Change in VV backscatter. Walls and roofs raise it'], ['16', 'd_vh', 'Sentinel-1 radar', 'Change in VH backscatter. Falls when trees are removed'],
             ['17', 'vv1', 'Sentinel-1 radar', 'VV after'], ['18', 'd_ratio', 'Sentinel-1 radar', 'Change in VH minus VV'],
             ['19', 'old_in *', 'Open Buildings', 'Share of the patch inside an old building footprint (high = probably old building, not new)'],
             ['20', 'old_near', 'Open Buildings', 'Old buildings nearby'], ['21', 'slope', 'GLO-30 DEM', 'Ground slope in degrees']],
            ['#', 'Feature', 'Source', 'Meaning'], [8, 22, 30, 120]),
          Paragraph('* = also used by RF5. RF5 uses only these 5: base, feb, d_bright, d_vv, old_in. The most useful features for RF-21 on the hilly test were d_bright, ndvi1, bsi1 and d_ndvi (all Sentinel-2).', CAP)]
    # ---------------- pipeline
    s += [PageBreak(), Paragraph('4. Pipeline (step by step)', H2), IMG(f_flow, 165),
          Pp('<b>Step 1. Download.</b> For each village, monthly Dynamic World, Sentinel-2 and Sentinel-1 images for both periods, plus Open Buildings and slope, were exported from Earth Engine at 10 m.'),
          Pp('<b>Step 2. Compare.</b> Each month of 2025-26 was compared with the same month of 2024-25. The village-wide average change was subtracted so that a general shift (for example a wetter year) is not counted as construction.'),
          Pp('<b>Step 3. Candidates.</b> A pixel became a candidate if: built score before was below 0.35, it rose by at least 0.10, at least 2 months had clear data, and at least 3 pixels touched each other. This gave <b>840 candidate patches</b> in the 5 villages.'),
          Pp('<b>Step 4. Features.</b> The 21 features above were averaged over each patch.'),
          Pp('<b>Step 5. Model.</b> RF-21 is a Random Forest (500 decision trees, at least 3 patches per leaf, classes balanced), trained 5 times with different random seeds and averaged. '
             'It learned from <b>680 patches checked on photos in 15 earlier villages</b> (Test 1, 2, 3). It never saw the hilly villages before testing.'),
          Pp('<b>Step 6. Flag.</b> Every candidate got a score. Score of 0.5 or more = flagged. Score of 0.7 or more = strict flag.'),
          Pp('<b>Step 7. Check.</b> Each patch was checked on Esri photos (before ~Feb 2025, after ~Apr 2026) as NEW, CLEARED, NO (or NO-CROP, NO-QUARRY, NO-TREECUT) or UNSURE. The checker did not see the model score.')]
    # ---------------- testing
    s += [PageBreak(), Paragraph('5. How it was tested', H2),
          Pp('<b>Test A: random sample (fair for recall).</b> 240 of the 840 candidates were picked at random. 8 were unsure, so 232 were counted. 49 had real change. '
             'Both models were scored on these. Because no model chose the sample, this shows how many of all real changes each model catches.'),
          Pp('<b>Test B: every flag (fair for precision).</b> Every patch flagged by RF-21 or RF5 in all 840 candidates (132 patches) was checked on photos. '
             'This shows how clean each model\'s full list is. All 132 are shown in section 8.'),
          Pp('<b>Test C: is it the features or the extra training data?</b> Both models were also trained on exactly the same data (only the 234 Test 1 labels) and scored on the random samples of Test 2, Test 3 and the hilly villages.'),
          Pp('<b>Choosing RF-21.</b> Before this, 14 model types (logistic regression, LDA, Naive Bayes, kNN, SVM, neural network, Random Forest, Extra Trees, gradient boosting, XGBoost, LightGBM, CatBoost, stacking, CNN) '
             'and 12 feature sets were compared on the same data. Random Forest with these 21 features was among the best and the most stable. Satellite embeddings and CNNs did not help. Details are in the full report (Hilly_Model_Comparison_2025_2026.pdf).'),
          Paragraph('Test C result: same training data (234 Test 1 labels), random samples only', H3)]
    rows = []
    for r in HH.itertuples():
        rows.append([r.test.split(' (')[0], r.model.split(' (')[0], r.threshold, r.flagged, r.TP, r.FP, r.FN, r.TN, pct(r.precision), pct(r.recall)])
    s += [T(rows, ['Test villages', 'Model', 'Thr.', 'Flagged', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall'], [24, 20, 11, 16, 12, 12, 12, 13, 19, 16]),
          Paragraph('With the same small training data, 21 features alone are about as good as 5 (both flag few patches). The big gain on the hilly villages comes from <b>21 features + training on 15 villages together</b>: '
                    f'RF5 retrained on 15 villages reaches precision {pct(E.loc["RF5 retrained (15 villages) >= 0.5", "Precision"])} at recall {pct(E.loc["RF5 retrained (15 villages) >= 0.5", "Recall"])}, '
                    f'RF-21 on 15 villages reaches precision {pct(E.loc["RF-21 (recommended) >= 0.5", "Precision"])} at recall {pct(E.loc["RF-21 (recommended) >= 0.5", "Recall"])}.', CAP)]
    # ---------------- results per village
    s += [PageBreak(), Paragraph('6. Results village by village (every flag checked)', H2)]
    vr = []
    for v in VILL:
        g = F[F.village == v]; n = int((P.village == v).sum())
        for col, nm in (('rf21', 'RF-21'), ('rf5_deployed', 'RF5')):
            f = g[g[col] >= .5]; k = f[f.verdict != 'UNSURE']; f7 = g[g[col] >= .7]; k7 = f7[f7.verdict != 'UNSURE']
            vr.append([v if nm == 'RF-21' else '', n if nm == 'RF-21' else '', nm, len(f), int((k.verdict == 'REAL').sum()), pct((k.verdict == 'REAL').mean() if len(k) else np.nan),
                       len(f7), int((k7.verdict == 'REAL').sum()), pct((k7.verdict == 'REAL').mean() if len(k7) else np.nan)])
    s += [T(vr, ['Village', 'Candidates', 'Model', 'Flags 0.5', 'Real', 'Precision', 'Flags 0.7', 'Real', 'Precision'], [28, 18, 16, 18, 14, 20, 18, 14, 20], hl=[0, 2, 4, 6, 8]),
          Spacer(1, 4)]
    sv = S.groupby('village').agg(n=('y', 'size'), real=('y', 'sum'))
    rv = []
    for v in VILL:
        g = S[S.village == v]
        rv.append([v, int(sv.n[v]), int(sv.real[v]), int(((g.rf5_deployed >= .5) & (g.y == 1)).sum()), int(((g.rf21 >= .5) & (g.y == 1)).sum()), int(((g.rf21 >= .7) & (g.y == 1)).sum())])
    s += [Paragraph('Random sample: real changes found per village', H3), T(rv, ['Village', 'Checked (random)', 'Real change', 'Found by RF5 0.5', 'Found by RF-21 0.5', 'Found by RF-21 0.7'], [32, 26, 24, 32, 34, 32]),
          Pp('<b>What RF-21 gets wrong.</b> 28 of its 120 flags were not real. 16 of them are in Maranalloor and 6 in Velloor. 7 were fields prepared for crops, 1 a quarry edge, 1 tree cutting, and 19 showed no visible change (often the ground only looked drier in 2026). '
             '<b>What it misses.</b> In Puthoor, small new houses hidden under dense coconut and tree cover change only a few 10 m pixels, so many are missed.')]
    # ---------------- maps
    s += [PageBreak(), Paragraph('7. Maps: where the flags are', H2),
          Paragraph('Green = real change, red = not real, grey = unsure. Circle = flagged by both models, square = RF-21 only, triangle = RF5 only. Background = Esri photo of 2026.', CAP)]
    cells = [[IMG(vmap(v), 78)] for v in VILL] + [[Paragraph('', CAP)]]
    mt = Table([[cells[k][0], cells[k + 1][0]] for k in range(0, 6, 2)], colWidths=[91 * mm, 91 * mm])
    mt.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 1), ('RIGHTPADDING', (0, 0), (-1, -1), 1)])); s += [mt]
    # ---------------- all flagged images
    s += [PageBreak(), Paragraph('8. Every flagged patch (132)', H2),
          Pp('Each box: left photo = before (~Feb 2025), right photo = after (~Apr 2026), yellow outline = the patch. Bar colour = verdict (green real, red not real, grey unsure). '
             'Right side of the bar = which model flagged it. Bottom line = both model scores and patch size. Sorted by village, then by RF-21 score.')]
    for v in VILL:
        g = F[F.village == v].sort_values('rf21', ascending=False)
        k = g[g.verdict != 'UNSURE']; r21 = g[g.rf21 >= .5]; k21 = r21[r21.verdict != 'UNSURE']
        head = Paragraph(f'{v}: {len(g)} flagged patches. RF-21 flagged {len(r21)} ({int((k21.verdict == "REAL").sum())} real). RF5 flagged {int((g.rf5_deployed >= .5).sum())} ({int(((g.rf5_deployed >= .5) & (g.verdict == "REAL")).sum())} real).', H3)
        ims = [IMG(tile(r), 88) for r in g.itertuples()]
        if len(ims) % 2: ims.append(Paragraph('', SM))
        tb = Table([ims[i:i + 2] for i in range(0, len(ims), 2)], colWidths=[91 * mm, 91 * mm])
        tb.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 1), ('RIGHTPADDING', (0, 0), (-1, -1), 1), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
        s += [head, tb, PageBreak()]
    # ---------------- end
    s += [Paragraph('9. Limits and next steps', H2),
          Pp('<b>Limits.</b> The photos were checked by Claude, not yet by a person. The random test has 49 real changes, so each percentage is about +/- 8 points. '
             'Some 2026 photos in Thirumittacode are hazy (5 unsure). Changes after April/May 2026 are not in the photos. Patches the model never made a candidate (no rise in Dynamic World) are not counted.'),
          Pp('<b>Recommended use.</b> Use RF-21 at 0.5 to find most new construction (about 3 in 4 flags real). Use 0.7 for a short, high-confidence list (about 4 in 5 real).'),
          Pp('<b>Next steps.</b> (1) Replace RF5 with RF-21 on the website. (2) A person checks the 132 flagged patches. (3) Add more labels of small houses under tree cover (Puthoor type) to improve recall.'),
          Spacer(1, 6), Paragraph('Files: Downloads/wayanad_final/v4 (simple_report.py, simple_eval.py, report/all_flags.csv, report/h2h.csv, report/hill_eval.csv, hill/outputs/labels.csv, report/flag_labels.txt).', CAP)]
    def foot(c, d):
        c.saveState(); c.setFont('Helvetica', 7); c.setFillColor(colors.grey); c.drawString(15 * mm, 9 * mm, 'RF-21 on 5 hilly villages, 2025 to 2026'); c.drawRightString(195 * mm, 9 * mm, f'Page {d.page}'); c.restoreState()
    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=12 * mm, bottomMargin=15 * mm, title='RF-21 on 5 hilly villages')
    doc.build(s, onFirstPage=foot, onLaterPages=foot); print('saved', OUT)
if __name__ == '__main__':
    build()
