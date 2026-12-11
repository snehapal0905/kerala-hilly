"""Hilly-village model comparison report -> Desktop/Hilly_Model_Comparison_2025_2026.pdf
Inputs: res_grid.csv, res_cnn.csv, an_all_results.csv, an_importance.csv, an_forward.csv, hill_grid.parquet, hill_cnn.parquet,
oof_grid.parquet, report/hill_eval.csv, report/hill_scored_sample.csv, report/hill_preds.csv, report/fig_kerala.png, report/fig_hill_*.png"""
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import precision_recall_curve, average_precision_score as AP
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RImage, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, 'report')
OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Hilly_Model_Comparison_2025_2026.pdf')
ex = lambda f: os.path.exists(os.path.join(H, f))
# ---------------------------------------------------------------- data
G = pd.read_csv(os.path.join(H, 'res_grid.csv'))
C = pd.read_csv(os.path.join(H, 'res_cnn.csv')) if ex('res_cnn.csv') else pd.DataFrame()
ALL = pd.concat([G, C], ignore_index=True)
AN = pd.read_csv(os.path.join(H, 'an_all_results.csv')) if ex('an_all_results.csv') else None
IMP = pd.read_csv(os.path.join(H, 'an_importance.csv')) if ex('an_importance.csv') else None
FW = pd.read_csv(os.path.join(H, 'an_forward.csv')) if ex('an_forward.csv') else None
HG = pd.read_parquet(os.path.join(H, 'hill_grid.parquet'))
HCN = pd.read_parquet(os.path.join(H, 'hill_cnn.parquet')) if ex('hill_cnn.parquet') else None
OOF = pd.read_parquet(os.path.join(H, 'oof_grid.parquet'))
E = pd.read_csv(os.path.join(R, 'hill_eval.csv')); S = pd.read_csv(os.path.join(R, 'hill_scored_sample.csv')); P = pd.read_csv(os.path.join(R, 'hill_preds.csv'))
A = pd.read_csv(os.path.join(H, 'all.csv'), low_memory=False, usecols=['id', 'village', 'test', 'y', 'label'])
TER = pd.read_csv(os.path.join(H, 'village_terrain.csv')).set_index('name')
yh = S.y.astype(int).values; base_rate = yh.mean()
FSN = {'RF5 (current 5)': 'RF5 set (5 features, current)', 'RF5 + embedding sim': 'RF5 + embedding similarity', 'DW only': 'Dynamic World only (8)',
       'DW+S2': 'DW + Sentinel-2 (14)', 'DW+S2+S1': 'DW + S2 + Sentinel-1 radar (18)', 'Old all 21': 'All 21 original features',
       'Old + DW classes': '21 + DW class changes (29)', 'Old + DW cls + terrain/texture': '21 + DW classes + terrain/texture (33)',
       'Everything (no raw emb)': 'Everything except raw embedding (45)', 'Embedding sim only': 'Embedding similarity only (4)',
       'Embedding sim + PCA': 'Embedding sim + 8 PCA (12)', 'Embedding raw 128 + sim': 'Raw embeddings 128 + sim (132)'}
ORDER = list(FSN)
BLUE, RED, ORG, GRN, GRY, PUR = '#1f5fbf', '#d6262f', '#e08a00', '#1a9850', '#8c8c8c', '#7a3fc2'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold'})
def save(fig, n): p = os.path.join(R, n); fig.tight_layout(); fig.savefig(p, dpi=180); plt.close(fig); return p
# ---------------------------------------------------------------- figures
# heatmaps
def heat():
    mods = ['Logistic L1', 'Logistic L2', 'LDA', 'Naive Bayes', 'kNN (k=15)', 'SVM RBF', 'MLP (32-16)', 'Random Forest', 'Extra Trees', 'HistGradBoost', 'XGBoost', 'LightGBM', 'CatBoost', 'Stack (LR+RF+XGB)']
    fig, axs = plt.subplots(2, 1, figsize=(9.6, 10.4))
    cm = LinearSegmentedColormap.from_list('c', ['#f7f7f7', '#c6dbef', '#4292c6', '#08306b'])
    for ax, col, t in ((axs[0], 'AP', 'A. Leave-one-village-out on 15 villages (680 labels)'), (axs[1], 'H_AP', 'B. Blind test on 5 hilly villages (232 labels)')):
        M = G.pivot_table(index='features', columns='model', values=col).reindex(index=ORDER, columns=mods)
        im = ax.imshow(M.values, cmap=cm, vmin=.2, vmax=.68, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                if np.isfinite(v): ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.4, color='white' if v > .52 else 'k')
        ax.set_xticks(range(len(mods))); ax.set_xticklabels(mods, rotation=35, ha='right', fontsize=8); ax.set_title(t, fontsize=10)
        ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([FSN[o] for o in ORDER], fontsize=8)
        fig.colorbar(im, ax=ax, shrink=.8, label='AP (higher is better)')
    fig.tight_layout()
    p = os.path.join(R, 'fig_heat.png'); fig.savefig(p, dpi=180, bbox_inches='tight'); plt.close(fig); return p
def models_bar():
    D = ALL[ALL.features.isin(['Old all 21']) | ALL.model.str.contains('CNN')].copy()
    D['name'] = D.model.where(~D.model.str.contains('CNN'), D.model)
    D = D.sort_values('H_AP')
    fig, ax = plt.subplots(figsize=(7.4, 4.6)); yy = np.arange(len(D))
    ax.barh(yy + .2, D.AP, .4, color=BLUE, label='15 villages (leave-one-village-out)')
    ax.barh(yy - .2, D.H_AP, .4, color=RED, label='5 hilly villages (blind)')
    for i, (a, b) in enumerate(zip(D.AP, D.H_AP)): ax.text(a + .005, i + .2, f'{a:.2f}', va='center', fontsize=6.3); ax.text(b + .005, i - .2, f'{b:.2f}', va='center', fontsize=6.3)
    ax.set_yticks(yy); ax.set_yticklabels(D.name, fontsize=7.2); ax.set_xlim(0, .78); ax.axvline(base_rate, color=GRY, ls=':', lw=1)
    ax.set_xlabel('Average precision (dotted line = random guess on hilly)'); ax.set_title('Every model on the same 21 features (CNNs use image windows)')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2, fontsize=7)
    return save(fig, 'fig_models.png')
def featset_bar():
    fig, ax = plt.subplots(figsize=(7.4, 4.3)); mods = [('Random Forest', BLUE), ('Extra Trees', GRN), ('Logistic L1', ORG), ('Stack (LR+RF+XGB)', PUR)]
    yy = np.arange(len(ORDER)); w = .2
    for k, (m, c) in enumerate(mods):
        v = G[G.model == m].set_index('features').reindex(ORDER).H_AP
        ax.barh(yy + (1.5 - k) * w, v, w, color=c, label=m)
    ax.set_yticks(yy); ax.set_yticklabels([FSN[o] for o in ORDER], fontsize=7.2); ax.invert_yaxis(); ax.axvline(base_rate, color=GRY, ls=':', lw=1)
    ax.set_xlabel('Average precision on the 5 hilly villages'); ax.set_title('Which feature set works on hilly villages'); ax.legend(fontsize=7, loc='lower right'); ax.set_xlim(0, .72)
    return save(fig, 'fig_featsets.png')
def pr():
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    cur = [('RF5 deployed (Test 1 labels)', S.rf5_deployed, GRY, '--'), ('RF5 retrained (15 villages)', S.rf5_retrained, ORG, '-'),
           ('RF-21 (recommended)', S.rf21, RED, '-'), ('ExtraTrees-21', S.et21, GRN, '-')]
    st = HG.set_index('uid'); k = 'Old all 21|Stack (LR+RF+XGB)'
    sa = A[A.test == 'HILL'].assign(uid=lambda d: 'hill:' + d.id).set_index('id').uid
    if k in st.columns: cur.append(('Stack-21 (LR+RF+XGB)', st.loc[S.id.map(sa), k].values, PUR, '-'))
    if HCN is not None:
        hc = HCN.set_index('uid')
        for c, col in zip([c for c in HCN.columns if c != 'uid'], [BLUE, '#4aa3df']): cur.append((c, hc.loc[S.id.map(sa), c].values, col, ':'))
    for n, p, c, ls in cur:
        pp, rr, _ = precision_recall_curve(yh, p); ax.plot(rr, pp, color=c, ls=ls, lw=1.6, label=f'{n}  (AP {AP(yh, p):.2f})')
    r3 = S.r3 == 1; ax.plot(((r3) & (yh == 1)).sum() / yh.sum(), yh[r3].mean(), 'k^', ms=7, label='Rule 3')
    ax.axhline(base_rate, color=GRY, lw=.8, ls=':'); ax.set_xlabel('Recall (share of real changes found)'); ax.set_ylabel('Precision (share of flags that are real)')
    ax.set_ylim(0, 1.03); ax.set_xlim(0, 1); ax.legend(fontsize=6.5, loc='upper right'); ax.set_title('Precision-recall on the 5 hilly villages (232 random patches)')
    return save(fig, 'fig_pr.png')
def found_bar():
    pick = ['Rule 3', 'RF5 deployed (Test 1 labels) >= 0.5', 'RF5 retrained (15 villages) >= 0.5', 'RF-21 (recommended) >= 0.5', 'RF-21 (recommended) >= 0.7', 'ExtraTrees-21 >= 0.5', 'ExtraTrees-21 >= 0.7']
    D = E.set_index('Method').loc[pick]
    fig, ax = plt.subplots(figsize=(7.4, 3.6)); x = np.arange(len(D))
    ax.bar(x, D.TP, color=GRN, label='TP: real change, flagged'); ax.bar(x, D.FP, bottom=D.TP, color=RED, label='FP: flagged, no change')
    ax.bar(x, D.FN, bottom=D.TP + D.FP, color='#d9d9d9', label='FN: real change, missed')
    for i, r in enumerate(D.itertuples()): ax.text(i, r.TP + r.FP + r.FN + 1, f'P {r.Precision:.0%}\nR {r.Recall:.0%}', ha='center', fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([p.replace(' (Test 1 labels)', '\ndeployed').replace(' (15 villages)', '\nretrained').replace(' (recommended)', '').replace(' >= ', '\n>= ') for p in pick], fontsize=6.6)
    ax.set_ylim(0, 85); ax.set_ylabel('patches'); ax.legend(fontsize=6.8, ncol=3, loc='upper left'); ax.set_title('What each method finds among the ' + str(int(yh.sum())) + ' real changes (hilly test)')
    return save(fig, 'fig_found.png')
def village_bar():
    V = S.groupby('village').agg(real=('y', 'sum'), n=('y', 'size'))
    for c, nm in (('rf5_deployed', 'RF5 deployed'), ('rf21', 'RF-21')):
        V[nm + ' TP'] = S[(S[c] >= .5) & (S.y == 1)].groupby('village').size(); V[nm + ' FP'] = S[(S[c] >= .5) & (S.y == 0)].groupby('village').size()
    V = V.fillna(0).sort_values('real', ascending=False); x = np.arange(len(V))
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.bar(x - .27, V.real, .27, color='#bdbdbd', label='real changes in sample')
    ax.bar(x, V['RF5 deployed TP'], .27, color=GRY, label='RF5 deployed: found'); ax.bar(x, V['RF5 deployed FP'], .27, bottom=V['RF5 deployed TP'], color=GRY, alpha=.35, hatch='//', label='RF5 deployed: false flags')
    ax.bar(x + .27, V['RF-21 TP'], .27, color=RED, label='RF-21: found'); ax.bar(x + .27, V['RF-21 FP'], .27, bottom=V['RF-21 TP'], color=RED, alpha=.3, hatch='//', label='RF-21: false flags')
    ax.set_xticks(x); ax.set_xticklabels([f'{v}\n{TER.slope[v]:.1f}°, n={int(V.n[v])}' for v in V.index], fontsize=7); ax.legend(fontsize=6.5, ncol=2); ax.set_ylabel('patches')
    ax.set_title('Hilly villages one by one (threshold 0.5)'); return save(fig, 'fig_village.png'), V
GRP = {'base': 'DW', 'now': 'DW', 'drise': 'DW', 'nrise': 'DW', 'jfm_n': 'DW', 'feb': 'DW', 'dtrees': 'DW', 'lpx': 'DW', 'd_ndvi': 'S2', 'd_ndbi': 'S2', 'd_bsi': 'S2',
       'd_bright': 'S2', 'ndvi1': 'S2', 'bsi1': 'S2', 'd_vv': 'S1', 'd_vh': 'S1', 'vv1': 'S1', 'd_ratio': 'S1', 'old_in': 'Context', 'old_near': 'Context', 'slope': 'Context'}
GC = {'DW': BLUE, 'S2': GRN, 'S1': ORG, 'Context': PUR, 'DW classes': '#4aa3df', 'Terrain/texture': '#8c6d31', 'Embedding': GRY}
def grp(f):
    if f in GRP: return GRP[f]
    if f.startswith('dd_') or f == 'p1_bare': return 'DW classes'
    if f in ('elev', 'slope30', 'd_tex', 'tex1'): return 'Terrain/texture'
    return 'Embedding'
def imp_fig():
    if IMP is None: return None
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.4))
    for ax, on in zip(axs, ('15 villages (in-sample)', 'hilly test')):
        D = IMP[(IMP.model == 'Random Forest') & (IMP.on == on)].nlargest(14, 'imp').iloc[::-1]
        ax.barh(range(len(D)), D.imp, xerr=D.sd, color=[GC[grp(f)] for f in D.feature], error_kw=dict(lw=.6))
        ax.set_yticks(range(len(D))); ax.set_yticklabels(D.feature, fontsize=7); ax.set_title(f'RF, all 45 features: {on}', fontsize=8.3); ax.set_xlabel('drop in AP when shuffled')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=k) for k, c in GC.items()], loc='lower center', ncol=7, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, .06, 1, 1)); p = os.path.join(R, 'fig_imp.png'); fig.savefig(p, dpi=180); plt.close(fig); return p
def fw_fig():
    if FW is None: return None
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for m, c in (('Logistic L1', ORG), ('Random Forest', BLUE)):
        D = FW[FW.model == m]; ax.plot(D.step, D.AP, 'o-', color=c, label=m)
        for s, a, f in zip(D.step, D.AP, D.added): ax.annotate(f, (s, a), xytext=(0, 6 if m == 'Logistic L1' else -11), textcoords='offset points', ha='center', fontsize=6.2, color=c)
    ax.set_xlabel('number of features'); ax.set_ylabel('AP (leave-one-village-out, 15 villages)'); ax.legend(fontsize=7); ax.set_title('Forward selection: best feature added at each step (from 45 features)')
    return save(fig, 'fig_forward.png')
def examples():
    s = S.copy(); out = []
    sets = [('Correct flags (TP): RF-21 >= 0.5 and real change', s[(s.rf21 >= .5) & (s.y == 1)].nlargest(4, 'rf21')),
            ('False flags (FP): RF-21 >= 0.5 but no change', s[(s.rf21 >= .5) & (s.y == 0)].nlargest(4, 'rf21')),
            ('Missed (FN): real change but RF-21 < 0.5', s[(s.rf21 < .5) & (s.y == 1)].nsmallest(4, 'rf21'))]
    for title, D in sets:
        fig, axs = plt.subplots(2, 4, figsize=(7.6, 4.1))
        for j in range(4):
            for i, suf in enumerate(('b', 'a')):
                ax = axs[i, j]; ax.axis('off')
                if j < len(D):
                    r = D.iloc[j]; ax.imshow(Image.open(os.path.join(H, 'hill/outputs/chips', f'{r.id}_{suf}.jpg')))
                    if i == 0: ax.set_title(f'{r.id} ({r.village})\n{r.label}\nRF-21 {r.rf21:.2f} | RF5 {r.rf5_deployed:.2f}', fontsize=6.3)
            axs[0, 0].text(-.08, .5, 'before\n~Feb 2025', transform=axs[0, 0].transAxes, rotation=90, va='center', ha='right', fontsize=7)
            axs[1, 0].text(-.08, .5, 'after\n~Apr 2026', transform=axs[1, 0].transAxes, rotation=90, va='center', ha='right', fontsize=7)
        fig.suptitle(title, fontsize=9, fontweight='bold'); out.append(save(fig, f'fig_ex{len(out)}.png'))
    return out
# ---------------------------------------------------------------- pdf helpers
ss = getSampleStyleSheet()
B = ParagraphStyle('b', parent=ss['BodyText'], fontSize=9.3, leading=12.8, spaceAfter=3)
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=15.5, textColor=colors.HexColor('#12357a'), spaceAfter=6)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=11.5, textColor=colors.HexColor('#12357a'), spaceBefore=8, spaceAfter=4)
SM = ParagraphStyle('sm', parent=B, fontSize=7.4, leading=9.2, spaceAfter=0)
CAP = ParagraphStyle('cap', parent=B, fontSize=7.8, leading=10, textColor=colors.HexColor('#555555'), spaceAfter=6)
BOX = ParagraphStyle('box', parent=B, backColor=colors.HexColor('#eef3fb'), borderColor=colors.HexColor('#9db4dc'), borderWidth=.6, borderPadding=6, spaceBefore=4, spaceAfter=10)
HI = colors.HexColor('#fff1d6'); HD = colors.HexColor('#dfe8f7')
P_ = lambda s: Paragraph(s, B)
def T(df, widths=None, hl=(), fs=SM):
    data = [[Paragraph(f'<b>{c}</b>', fs) for c in df.columns]] + [[Paragraph(str(v), fs) for v in r] for r in df.astype(str).values.tolist()]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#b8c2e0')), ('BACKGROUND', (0, 0), (-1, 0), HD), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
          ('TOPPADDING', (0, 0), (-1, -1), 1.6), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.6)]
    for i in hl: st.append(('BACKGROUND', (0, i + 1), (-1, i + 1), HI))
    t.setStyle(TableStyle(st)); return t
def IMG(p, w=178):
    im = Image.open(p); h = w * im.size[1] / im.size[0]; return RImage(p, w * mm, h * mm)
pct = lambda v: '-' if pd.isna(v) else f'{v:.0%}'
# ---------------------------------------------------------------- build
def build():
    f_heat, f_mod, f_fs, f_pr, f_found = heat(), models_bar(), featset_bar(), pr(), found_bar()
    f_vil, V = village_bar(); f_imp, f_fw = imp_fig(), fw_fig(); f_ex = examples()
    g = G.set_index(['features', 'model'])
    def hrow(f, m): return g.loc[(f, m)]
    rf5r, rf21g, et21g, st21 = hrow('RF5 (current 5)', 'Random Forest'), hrow('Old all 21', 'Random Forest'), hrow('Old all 21', 'Extra Trees'), hrow('Old all 21', 'Stack (LR+RF+XGB)')
    e = E.set_index('Method')
    ap = lambda c: AP(yh, S[c])
    s = []
    # ---- page 1: summary
    s += [Paragraph('New-building change model 2025 to 2026: comparison of models and features on 5 hilly villages', H1),
          P_('Period 1: Nov 2024 to Mar 2025. Period 2: Nov 2025 to Mar 2026. Ground truth: Esri Wayback photos (~Feb 2025 and ~Apr 2026). '
             'Report date: 7 Dec 2026.')]
    s += [Paragraph('<b>Main results</b><br/>'
                    f'1. 14 model types and 12 feature sets were compared (167 combinations, plus 2 CNNs). All were trained on the 680 labelled patches of 15 earlier villages and tested blind on 5 new hilly villages (232 randomly sampled patches, {int(yh.sum())} real changes).<br/>'
                    f'2. The current RF5 model (5 features) <b>does not transfer well</b> to hilly villages. As deployed, at score 0.5 it flags only {int(e.loc["RF5 deployed (Test 1 labels) >= 0.5", "Flagged"])} patches and finds {int(e.loc["RF5 deployed (Test 1 labels) >= 0.5", "TP"])} of {int(yh.sum())} real changes (recall {pct(e.loc["RF5 deployed (Test 1 labels) >= 0.5", "Recall"])}). Hilly AP {ap("rf5_deployed"):.2f}.<br/>'
                    f'3. <b>Best choice: Random Forest on all 21 original features (RF-21)</b>. On the hilly test at 0.5 it flags {int(e.loc["RF-21 (recommended) >= 0.5", "Flagged"])}, finds {int(e.loc["RF-21 (recommended) >= 0.5", "TP"])} of {int(yh.sum())} (recall {pct(e.loc["RF-21 (recommended) >= 0.5", "Recall"])}) at precision {pct(e.loc["RF-21 (recommended) >= 0.5", "Precision"])}. Hilly AP {ap("rf21"):.2f}. At 0.7 precision is {pct(e.loc["RF-21 (recommended) >= 0.7", "Precision"])}.<br/>'
                    f'4. Extra Trees and a stacked ensemble (LR + RF + XGBoost) on the same 21 features are equally good (hilly AP {et21g.H_AP:.2f} and {st21.H_AP:.2f}). Differences of 0.02 to 0.03 AP are within noise for 232 test patches.<br/>'
                    '5. <b>Feature set matters much more than model type.</b> Using all 14 Dynamic World and Sentinel-2 change features instead of only 5 raised hilly AP from 0.51 to 0.60 (median over models). Radar and context add a little more (0.61). Extra Dynamic World classes, terrain and texture did not help.<br/>'
                    '6. Google satellite embeddings (AlphaEarth) did not help: hilly AP 0.32 to 0.46 alone. The newest embedding is the 2025 annual layer, so it misses most of the Nov 2025 to Mar 2026 change.<br/>'
                    + (f'7. Deep learning (a CNN on 160 m image windows, and a CNN combined with the RF5 features) was clearly worse: hilly AP {C.H_AP.min():.2f} to {C.H_AP.max():.2f}.<br/>' if not C.empty else '')
                    + '8. Choosing a small feature set by forward selection looked best on the 15 villages (AP 0.70) but dropped to 0.52 to 0.61 on the hilly villages. It overfits.', BOX)]
    s += [Paragraph(f'Hilly blind test, all methods (232 counted patches, {int(yh.sum())} real change)', H2)]
    pick = ['Rule 3', 'RF5 deployed (Test 1 labels) >= 0.5', 'RF5 deployed (Test 1 labels) >= 0.7', 'RF5 retrained (15 villages) >= 0.5', 'RF5 retrained (15 villages) >= 0.7',
            'RF-21 (recommended) >= 0.5', 'RF-21 (recommended) >= 0.6', 'RF-21 (recommended) >= 0.7', 'ExtraTrees-21 >= 0.5', 'ExtraTrees-21 >= 0.7']
    D = E.set_index('Method').loc[pick].reset_index(); D['Precision'] = D.Precision.map(pct); D['Recall'] = D.Recall.map(pct)
    s += [T(D, [62 * mm, 16 * mm, 13 * mm, 13 * mm, 13 * mm, 13 * mm, 19 * mm, 17 * mm], hl=[5, 6, 7]),
          Paragraph('TP = real change and flagged. FP = flagged but no change. FN = real change but missed. TN = no change and not flagged. '
                    'Precision = TP / flagged. Recall = TP / all real changes. The hilly sample is purely random: no model chose which patches were checked, so every model is judged fairly.', CAP)]
    s += [PageBreak()]
    # ---- 1 study area
    s += [Paragraph('1. Study villages', H2),
          P_('The 5 hilly villages were picked as the steepest villages, by mean slope (Copernicus GLO-30), among Kerala villages that have good Esri before and after photos and were not used before. '
             'They were never used for training or tuning. Note that 4 earlier villages (Malapattam, Pattannur, Vellanad, Kizhakkoth) are also steep, so the training data already had some hilly ground.')]
    VV = A.groupby(['test', 'village']).agg(candidates=('id', 'size'), counted=('y', 'count'), real=('y', 'sum')).reset_index()
    VV['slope'] = VV.village.map(TER.slope).round(1); VV['district'] = VV.village.map(TER.district); VV['steep'] = VV.village.map(TER.steep).map(pct)
    VV['test'] = VV.test.map({'T1': 'Test 1', 'T2': 'Test 2', 'T3': 'Test 3', 'HILL': 'Hilly (new)'}); VV['real'] = VV.real.astype(int)
    VV = VV.sort_values(['test', 'slope'], ascending=[True, False])[['test', 'village', 'district', 'slope', 'steep', 'candidates', 'counted', 'real']]
    VV.columns = ['Group', 'Village', 'District', 'Mean slope (°)', 'Area > 10° slope', 'Candidates', 'Counted labels', 'Real change']
    hl = [i for i, g_ in enumerate(VV.Group) if g_.startswith('Hilly')]
    s += [KeepTogether([IMG(os.path.join(R, 'fig_kerala.png'), 86), Paragraph('Figure 1. The 20 villages. Red = new hilly test villages.', CAP)])]
    s += [T(VV, [22 * mm, 28 * mm, 30 * mm, 20 * mm, 20 * mm, 19 * mm, 19 * mm, 18 * mm], hl=hl),
          Paragraph('Hilly labels were checked on Esri before/after photos by Claude, blind to every model score. 8 of 240 sampled patches were UNSURE and are left out. All real-change patches and all RF-21 false flags were then checked a second time. One label was corrected (PUT-00401: NO to NEW, a new building is clearly visible). '
                    'Real change = NEW building or CLEARED land. Training labels for Test 1 to 3 come from the earlier checks.', CAP), PageBreak()]
    # ---- 2 method
    s += [Paragraph('2. How the comparison was done', H2),
          P_('<b>Step 1. Candidates.</b> Same gate as before: Dynamic World built score below 0.35 in Period 1, rise of at least 0.10, at least 2 valid months, patch of at least 3 pixels. The 5 hilly villages gave 840 candidates.'),
          P_('<b>Step 2. Features.</b> 150 new features were added from Earth Engine to every patch of all 20 villages, on top of the 21 original features. They were grouped into 12 feature sets (table below).'),
          P_('<b>Step 3. Training and validation.</b> Each model and feature set was trained with leave-one-village-out on the 15 labelled villages: train on 14, predict the 15th, repeat. This shows how a model does on a village it has never seen.'),
          P_('<b>Step 4. Blind hilly test.</b> Each model was then trained on all 15 villages and scored the 232 hilly labels.'),
          P_('<b>Main score: average precision (AP).</b> AP summarises precision over all thresholds. Random guessing gives AP equal to the share of real change (0.21 on the hilly set). 1.0 is perfect.')]
    FD = pd.DataFrame([
        ['Dynamic World (8)', 'base, now, drise, nrise, jfm_n, feb, dtrees, lpx', 'Built score before and after, rise, share of months that rose, valid Jan-Mar months, February rise, tree change, patch size'],
        ['Sentinel-2 (6)', 'd_ndvi, d_ndbi, d_bsi, d_bright, ndvi1, bsi1', 'Change in vegetation, built-up, bare soil and brightness indices. After values'],
        ['Sentinel-1 radar (4)', 'd_vv, d_vh, vv1, d_ratio', 'Radar backscatter change. New roofs and walls raise VV'],
        ['Context (3)', 'old_in, old_near, slope', 'Share inside Google Open Buildings footprints, buildings nearby, slope'],
        ['DW classes (8)', 'dd_bare, dd_crops, dd_grass, dd_shrub, dd_trees, dd_water, dd_built, p1_bare', 'Change in every Dynamic World class'],
        ['Terrain/texture (4)', 'elev, slope30, d_tex, tex1', 'Elevation, GLO-30 slope, Sentinel-2 NIR texture change'],
        ['Embedding (4 + 8 + 128)', 'esim, esim_min, esim_p10, esim_d, epc0-7, raw 64+64', 'Google AlphaEarth 2024 vs 2025: similarity, 8 PCA parts, raw vectors'],
    ], columns=['Group', 'Features', 'What it measures'])
    s += [T(FD, [30 * mm, 58 * mm, 90 * mm]), Spacer(1, 6)]
    MD = pd.DataFrame([['Linear', 'Logistic L1, Logistic L2, LDA', 'Simple, stable, easy to explain'],
                       ['Probabilistic / distance', 'Naive Bayes, kNN (k=15), SVM (RBF)', 'Classic baselines'],
                       ['Neural', 'MLP (32-16), CNN on 16x16 px windows (37 bands), hybrid CNN + RF5', 'Learn from raw pixels around the patch'],
                       ['Tree ensembles', 'Random Forest, Extra Trees, HistGradBoost, XGBoost, LightGBM, CatBoost', 'Handle non-linear rules'],
                       ['Ensemble', 'Stacking: Logistic + RF + XGBoost, combined by logistic', 'Combines strengths']], columns=['Family', 'Models', 'Note'])
    s += [T(MD, [32 * mm, 92 * mm, 54 * mm]), Paragraph('All models use class balancing, because only about 1 in 4 patches is real change.', CAP), PageBreak()]
    # ---- 3 full grid
    s += [Paragraph('3. Full comparison: every model on every feature set', H2), IMG(f_heat, 158),
          Paragraph('Figure 2. AP for 14 models x 12 feature sets. Top (A): unseen-village test on the 15 earlier villages. Bottom (B): blind test on the 5 hilly villages. Darker = better.', CAP),
          P_('Key reading: on the old villages the small RF5 set is already near the top (median AP 0.63). On the hilly villages it falls to a median of 0.51. '
             'Sets with the full DW and S2 features stay at about 0.60 (median). So the extra features make the model hold up in new and hilly terrain. Embedding-only sets are weak everywhere.'), PageBreak()]
    s += [IMG(f_fs, 170), Paragraph('Figure 3. Hilly AP for each feature set with 4 strong models. The dotted line is random guessing.', CAP), IMG(f_mod, 170),
          Paragraph('Figure 4. Every model type on the 21 features. Blue = unseen-village test on 15 villages. Red = hilly blind test.', CAP), PageBreak()]
    if AN is not None:
        X = AN.sort_values('combined', ascending=False).head(15)
        X = pd.DataFrame({'Feature set': X.features.map(lambda f: FSN.get(f, f)), 'Model': X.model, 'AP 15 villages (90% CI)': [f'{a:.2f} ({l:.2f}-{h:.2f})' for a, l, h in zip(X.AP, X.AP_lo, X.AP_hi)],
                          'AP hilly (90% CI)': [f'{a:.2f} ({l:.2f}-{h:.2f})' for a, l, h in zip(X.H_AP, X.H_AP_lo, X.H_AP_hi)], 'AP on steep villages': X.steep_AP.round(2),
                          'Hilly P / flags at 0.5': [f'{pct(p)} / {int(n)}' for p, n in zip(X.H_P05, X.H_N05)]})
        s += [Paragraph('Top 15 combinations (ranked by the mean of both AP scores)', H2), T(X, [44 * mm, 30 * mm, 28 * mm, 28 * mm, 20 * mm, 24 * mm]),
              Paragraph('CI = 90% range from re-sampling whole villages 1000 times. The ranges overlap a lot, so the top 10 are statistically tied. '
                        '"Steep villages" pools all patches from the 9 villages with mean slope of 7° or more. Random Forest on 21 features was chosen because it is near the top on both tests, has the highest hilly precision at 0.5 among these 15, and is the same family as the deployed model. Logistic and stacked models flag many more patches at 0.5, so for them a higher threshold such as 0.7 is needed.', CAP)]
    # ---- 4 hilly detail
    s += [PageBreak(), Paragraph('4. Hilly blind test in detail', H2), IMG(f_pr, 150),
          Paragraph('Figure 5. Precision-recall curves on the hilly set. A curve further up and to the right is better. RF5 as deployed (grey dashed) has high precision only for its few top flags, then falls fast.', CAP),
          IMG(f_found, 170), Paragraph('Figure 6. TP, FP and missed changes for each method. P = precision, R = recall.', CAP), PageBreak(),
          Paragraph('RF5 on earlier tests compared with the hilly test', H2),
          T(pd.DataFrame([['Test 1 (5 villages, leave-one-village-out)', '40 / 50%', '18 / 72%', '234 / 51'],
                          ['Test 2 (5 villages)', '70 / 51%', '11 / 73%', '237 / 76'],
                          ['Test 3 (5 villages)', '36 / 64%', '12 / 75%', '209 / 50'],
                          ['Hilly (5 villages, purely random sample)', f"{int(e.loc['RF5 deployed (Test 1 labels) >= 0.5','Flagged'])} / {pct(e.loc['RF5 deployed (Test 1 labels) >= 0.5','Precision'])}", f"{int(e.loc['RF5 deployed (Test 1 labels) >= 0.7','Flagged'])} / {pct(e.loc['RF5 deployed (Test 1 labels) >= 0.7','Precision'])}", f'232 / {int(yh.sum())}'],
                          ['Hilly, RF-21 (new)', f"{int(e.loc['RF-21 (recommended) >= 0.5','Flagged'])} / {pct(e.loc['RF-21 (recommended) >= 0.5','Precision'])}", f"{int(e.loc['RF-21 (recommended) >= 0.7','Flagged'])} / {pct(e.loc['RF-21 (recommended) >= 0.7','Precision'])}", f'232 / {int(yh.sum())}']],
                         columns=['Test', 'Flagged / precision at 0.5', 'Flagged / precision at 0.7', 'Counted / real change']), [70 * mm, 38 * mm, 38 * mm, 32 * mm], hl=[4]),
          Paragraph('On the hilly villages RF5 keeps a high precision but flags very few patches, so it misses most of the change. In Test 2 and 3 the sample also included every RF5 flag, so those samples hold more flagged patches than a purely random one.', CAP),
          IMG(f_vil, 170),
          Paragraph('Figure 7. Hilly villages one by one at threshold 0.5.', CAP)]
    VT = V.reset_index()[['village', 'n', 'real', 'RF5 deployed TP', 'RF5 deployed FP', 'RF-21 TP', 'RF-21 FP']].copy()
    VT.insert(1, 'slope', VT.village.map(TER.slope).round(1)); VT = VT.astype({c: int for c in VT.columns[2:]})
    VT.columns = ['Village', 'Slope (°)', 'Counted', 'Real change', 'RF5 TP', 'RF5 FP', 'RF-21 TP', 'RF-21 FP']
    s += [T(VT, [32 * mm, 18 * mm, 18 * mm, 22 * mm, 18 * mm, 18 * mm, 20 * mm, 20 * mm]),
          P_('Maranalloor, Puthoor and Velloor hold almost all the change. RF-21 finds far more of it than RF5. 7 of the 9 RF-21 false flags are in Maranalloor: mostly plots with dry bare ground, tree cutting and thinned plantation. The others are a quarry edge (Thirumittacode) and a crop field (Velloor). '
             '<b>Puthoor is the weak spot:</b> RF-21 finds only 4 of its 16 changes. Most of them are small new houses inside dense coconut and tree cover. These change only a few 10 m pixels, so Dynamic World and Sentinel-2 barely see them.')]
    # ---- 5 features
    if f_imp:
        s += [PageBreak(), Paragraph('5. Which features matter', H2), IMG(f_imp, 172),
              Paragraph('Figure 8. Permutation importance: how much AP drops when one feature is randomly shuffled. Left: on the training villages. Right: on the hilly test. Colour = feature group.', CAP)]
    if f_fw:
        s += [IMG(f_fw, 165), Paragraph('Figure 9. Forward selection. Starting from nothing, the single feature that raises AP most is added at each step.', CAP)]
        FH = pd.read_csv(os.path.join(H, 'an_forward_hill.csv'))
        FH = pd.DataFrame({'Model': FH.model, 'Features picked by forward selection': FH.features.str.replace('forward ', ''), 'AP 15 villages': FH.lovo_AP,
                           'AP hilly': FH.hilly_AP.round(2), 'Hilly flags / TP at 0.5': [f'{a} / {b}' for a, b in zip(FH.flagged, FH.TP)], 'Hilly precision at 0.5': FH.precision.map(pct)})
        s += [KeepTogether([Paragraph('Do the forward-selected features also work on hilly villages?', H2), T(FH, [24 * mm, 70 * mm, 18 * mm, 16 * mm, 26 * mm, 24 * mm]),
              Paragraph(f'No. These small sets score best on the 15 villages they were picked on (AP up to 0.70), but on the hilly villages they fall to 0.52 to 0.61. RF-21 scores {ap("rf21"):.2f} there. '
                        'Picking features on the same villages overfits. The fixed set of 21 features is the safer choice. The features that keep coming up are d_bright, ndvi1 and bsi1 (Sentinel-2 brightness, vegetation and bare soil) and patch size.', CAP)])]
    if not C.empty:
        CC = C[['model', 'AP', 'H_AP', 'H_P05', 'H_N05']].copy(); CC.columns = ['CNN model', 'AP 15 villages', 'AP hilly', 'Hilly precision at 0.5', 'Hilly flags at 0.5']
        CC['Hilly precision at 0.5'] = CC['Hilly precision at 0.5'].map(pct)
        s += [Paragraph('CNN results', H2), T(CC, [60 * mm, 28 * mm, 25 * mm, 35 * mm, 30 * mm]),
              Paragraph('The CNN sees a 16 x 16 pixel (160 m) window with 37 bands: monthly DW built and trees, Sentinel-2 and Sentinel-1 before and after. To keep the run time short it was trained once per fold (30 epochs) with flips and rotations. Both CNNs are clearly below the tabular models (hilly AP 0.40 and 0.45 against about 0.63). With only 680 labels a CNN cannot learn more than the hand-made change features already give.', CAP)]
    # ---- 6 maps
    s += [PageBreak(), Paragraph('6. Maps of the hilly villages', H2),
          P_('Yellow line = village boundary. Thin white outline = candidate patch not in the random sample. Coloured outline = checked label. Green circle = flagged by RF-21 at 0.5 (all 840 candidates were scored). '
             f'RF-21 flags {int(P.flag.sum())} of the 840 candidates in total.')]
    cells = []
    for v in ('Maranalloor', 'Puthoor', 'Velloor', 'Thirumittacode', 'Pilakkad'):
        n = P[P.village == v]
        cells.append([IMG(os.path.join(R, f'fig_hill_{v}.png'), 86), Paragraph(f'{v}: {len(n)} candidates, {int(n.flag.sum())} flagged by RF-21, {int((n.rf5_deployed >= .5).sum())} by RF5 deployed.', CAP)])
    cells.append([Paragraph('', CAP)])
    mt = Table([cells[k:k + 2] for k in range(0, 6, 2)], colWidths=[90 * mm, 90 * mm])
    mt.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 1), ('RIGHTPADDING', (0, 0), (-1, -1), 1)]))
    s += [mt]
    # ---- 7 examples
    s += [PageBreak(), Paragraph('7. Examples from the hilly test', H2)]
    for i, p in enumerate(f_ex): s += [IMG(p, 168), Spacer(1, 4)]
    s += [Paragraph('Top row: Esri photo ~Feb 2025. Bottom row: Esri photo ~Apr 2026. Yellow outline = candidate patch.', CAP)]
    # ---- 8 conclusion
    s += [PageBreak(), Paragraph('8. Conclusion and next steps', H2),
          P_('<b>Recommended model: RF-21.</b> Random Forest, 500 trees, min leaf 3, balanced classes, average of 5 seeds, trained on all 680 labels from 15 villages, using the 21 original features.'),
          P_('<b>Thresholds.</b> Use 0.5 when the goal is to find most construction (about 7 in 10 flags real, about half of all changes found). Use 0.7 for a short, high-confidence list (about 3 in 4 flags real).'),
          P_('<b>What did not help:</b> satellite embeddings, extra Dynamic World classes, terrain and texture, deep CNNs, and complex boosting models. None beat a plain Random Forest on 21 features.'),
          P_('<b>Limits.</b> The hilly test has 232 patches and 49 real changes, so each precision has about +/- 8 points of uncertainty. Labels are from photo checks by Claude and were not checked by a person. '
             'Esri after photos are from April or May 2026, so changes after that are not seen. The thresholds 0.5 and 0.7 were not tuned on the hilly set.'),
          P_('<b>Next steps.</b> (1) Replace RF5 with RF-21 on the website and in the pipeline. (2) Have a person check the 49 hilly real changes and the RF-21 false flags. '
             '(3) Add a 2026 AlphaEarth embedding when Google releases it, and test again. (4) Collect more labels of small houses under tree cover (like Puthoor), which is where the model misses most.'),
          Spacer(1, 6), Paragraph('Files: Downloads/wayanad_final/v4 (scripts compare.py, cnn.py, analyze.py, imp_fw.py, hill_eval.py, maps.py, report.py; results res_grid.csv, res_cnn.csv, an_*.csv, report/hill_eval.csv, report/hill_preds.csv; hilly labels hill/outputs/labels.csv).', CAP)]
    def foot(c, d):
        c.saveState(); c.setFont('Helvetica', 7); c.setFillColor(colors.grey); c.drawString(15 * mm, 9 * mm, 'Change model 2025-2026: hilly village model comparison'); c.drawRightString(195 * mm, 9 * mm, f'Page {d.page}'); c.restoreState()
    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=13 * mm, bottomMargin=15 * mm, title='Hilly village model comparison 2025-2026')
    doc.build(s, onFirstPage=foot, onLaterPages=foot); print('saved', OUT)
if __name__ == '__main__':
    build()
