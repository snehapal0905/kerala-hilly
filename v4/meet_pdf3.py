"""Story-format meeting PDF: before -> what I did -> result, per step."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
T = 'C:/Users/Sneha/AppData/Local/Temp/'
OUT = 'C:/Users/Sneha/OneDrive/Desktop/Hilly_Work_Story.pdf'
GREEN, RED, DARK, YEL, GREY = '#2f7d55', '#b4441f', '#0f3b2e', '#fff1b3', '#eef3f0'

# ---- chart: TP and FP at each step
steps = [('Start\nRF5 0.5', 39, 13), ('Lower threshold\nRF5 0.35', 91, 43), ('+ Time-series\naverage 0.35', 132, 77),
         ('+ Time-series\ngeo-mean 0.39', 104, 42)]
fig, ax = plt.subplots(figsize=(10, 3.4), dpi=150); x = range(len(steps)); w = .38
ax.bar([i - w / 2 for i in x], [s[1] for s in steps], w, color=GREEN, label='TP = real changes found')
ax.bar([i + w / 2 for i in x], [s[2] for s in steps], w, color=RED, label='FP = false alarms')
for i, s in enumerate(steps):
    ax.text(i - w / 2, s[1] + 2, s[1], ha='center', fontsize=12, fontweight='bold'); ax.text(i + w / 2, s[2] + 2, s[2], ha='center', fontsize=12, fontweight='bold')
ax.set_xticks(list(x)); ax.set_xticklabels([s[0] for s in steps], fontsize=10); ax.set_yticks([]); ax.legend(frameon=False, fontsize=10, loc='upper left')
ax.set_title('Hilly 5 villages: how TP and FP changed at each step', fontsize=12)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(T + 's_main.png'); plt.close(fig)
# ---- chart: tree cover
fig, ax = plt.subplots(figsize=(7, 2.5), dpi=150); cats = ['Open area', 'Light trees', 'Trees', 'Dense trees']; v = [80, 58, 21, 8]
ax.barh(cats[::-1], v[::-1], color=[RED, RED, GREEN, GREEN])
for i, val in enumerate(v[::-1]): ax.text(val + 1, i, f'{val}%', va='center', fontsize=11, fontweight='bold')
ax.set_title('Share of real changes RF5 found, by tree cover', fontsize=11); ax.set_xticks([]); ax.set_xlim(0, 100)
for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(T + 's_tree.png'); plt.close(fig)
# ---- chart: new villages
fig, ax = plt.subplots(figsize=(7, 2.6), dpi=150); rows = [('RF5 alone (0.35)', 63, 67), ('Geo-mean (0.39)', 64, 46)]; x = range(2)
ax.bar([i - w / 2 for i in x], [r[1] for r in rows], w, color=GREEN, label='TP'); ax.bar([i + w / 2 for i in x], [r[2] for r in rows], w, color=RED, label='FP')
for i, r in enumerate(rows):
    ax.text(i - w / 2, r[1] + 1, r[1], ha='center', fontsize=12, fontweight='bold'); ax.text(i + w / 2, r[2] + 1, r[2], ha='center', fontsize=12, fontweight='bold')
ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows], fontsize=10); ax.set_yticks([]); ax.legend(frameon=False, fontsize=10)
ax.set_title('5 new hilly villages (model never saw them)', fontsize=11)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(T + 's_new.png'); plt.close(fig)

S = getSampleStyleSheet()
H = ParagraphStyle('h', parent=S['Title'], fontSize=22, leading=26, alignment=0)
H2 = ParagraphStyle('h2', parent=S['Heading2'], fontSize=16, leading=20, spaceBefore=6, textColor=colors.HexColor(DARK))
B = ParagraphStyle('b', parent=S['BodyText'], fontSize=11.5, leading=15.5)
C = ParagraphStyle('c', parent=B, fontSize=10.5, leading=14)
CH = ParagraphStyle('ch', parent=C, textColor=colors.white, fontName='Helvetica-Bold')
KEY = ParagraphStyle('k', parent=B, fontSize=13, leading=18, backColor=colors.HexColor(YEL), borderPadding=7, spaceBefore=8, spaceAfter=8)
P = lambda t, s=C: Paragraph(t, s)

def grid(data, widths, head=True, hl=None):
    t = Table(data, colWidths=widths, hAlign='LEFT')
    st = [('GRID', (0, 0), (-1, -1), .5, colors.HexColor('#9aa9a1')), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]
    if head: st += [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(DARK))]
    if hl: st += [('BACKGROUND', (0, r), (-1, r), colors.HexColor(YEL)) for r in hl]
    t.setStyle(TableStyle(st)); return t

# ---- page 1: whole story in one table
story = [
    ('1', 'RF5 at threshold 0.5 found very few real changes in hilly villages.', 'Compared 160+ models and feature combinations (random forest, extra trees, boosting, logistic, CNNs on photos).',
     'No model was clearly better. RF5 with 5 features stayed the best simple model.'),
    ('2', 'RF5 at 0.5: TP 39, FP 13. Recall only 18%.', 'Lowered the threshold to 0.35.', '<b>TP 91, FP 43</b>. Precision 68%, recall 40%. Sent to lead.'),
    ('3', 'Recall still 40%. 135 real changes missed. Reason unknown.', 'Checked every missed patch: tree cover, slope, patch size.',
     '<b>Reason: houses under trees.</b> Recall 80% in open areas, 8% under dense trees.'),
    ('4', 'Houses get hidden by trees again, so the Nov–Mar median misses them.', 'Added monthly time-series: looked at each month separately to catch the clearing moment.',
     '<b>TP 132, FP 77</b>. 41 more TP but 34 more FP. Lead: too many FP.'),
    ('5', 'Need more TP without more FP.', 'Changed average to geometric mean: √(RF5 × time-series). Flag only if both models agree.',
     '<b>TP 104, FP 42</b>. 13 more TP than RF5, no extra FP.'),
    ('6', 'Could published methods do better?', 'Tried CCDC (seasonal break detection) and NASA OPERA (vegetation disturbance).',
     'TP 101, FP 44. <b>No gain.</b> Limit is 10 m data, not the model.'),
    ('7', 'Some labels may be wrong.', 'Re-checked all 164 misses and false alarms by eye.',
     '49 "misses" were not real change. <b>TP 117, FP 29, precision 80%, recall 61%.</b>'),
    ('8', 'Does it work on villages the model never saw?', 'Ran it on 5 new hilly villages with no retraining.',
     '<b>TP 64, FP 46</b> vs RF5 63 / 67. Same TP, <b>21 fewer FP</b>.'),
]
W = [38, 200, 245, 268]
tbl = [[P('Step', CH), P('Before (what was the problem)', CH), P('What I did', CH), P('Result', CH)]] + [[P(a), P(b), P(c), P(d)] for a, b, c, d in story]
E = [Paragraph('Hilly villages: what I did, step by step', H),
     Paragraph('Villages: Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode (839 patches). TP = real change found, FP = false alarm, FN = real change missed.', B),
     Spacer(1, 6), grid(tbl, W, hl=[5, 8])]
E += [PageBreak(), Image(T + 's_main.png', width=740, height=252),
      Paragraph('<b>Final result on the hilly 5:</b> from TP 39 / FP 13 at the start to <b>TP 104 / FP 42</b> with the geo-mean method. Steps 4 to 5: the false alarms that time-series added (77) came back down to 42, while keeping more real changes than RF5 alone.', KEY)]

# ---- one card per step: before | what I did | after
def card(n, title, before, did, after, extra=None):
    row = [[P('<b>Before</b>', CH), P('<b>What I did</b>', CH), P('<b>Result</b>', CH)], [P(before, B), P(did, B), P(after, B)]]
    t = Table(row, colWidths=[245, 245, 260], hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (0, 0), colors.HexColor('#6b7a72')), ('BACKGROUND', (1, 0), (1, 0), colors.HexColor(DARK)), ('BACKGROUND', (2, 0), (2, 0), colors.HexColor(GREEN)),
                           ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor(GREY)), ('GRID', (0, 0), (-1, -1), .5, colors.white), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 8)]))
    items = [Paragraph(f'Step {n}. {title}', H2), t]
    if extra: items += [Spacer(1, 6)] + extra
    return KeepTogether(items + [Spacer(1, 10)])

num = lambda rows, hl=None: grid([[P(c, CH) for c in rows[0]]] + [[P(c) for c in r] for r in rows[1:]], [190] + [80] * (len(rows[0]) - 1), hl=hl)
E += [PageBreak(),
      card(1, 'Find the best model', 'RF5 (random forest, 5 features) gave few correct flags in hilly villages.',
           'Trained and compared 167 combinations: 14 model types × 12 feature sets, plus 2 CNNs on the photos. Each tested on villages it never saw.',
           'No model was significantly better than RF5. CNNs were worse. RF5 kept because it is simple and scales to all of Kerala.'),
      card(2, 'Lower the threshold', 'RF5 at 0.5: only 52 flags. Most real changes missed.',
           'Lowered the threshold from 0.5 to 0.35, so more patches get flagged.', 'Many more real changes found, precision still good. This version was sent to the lead.',
           [num([['RF5', 'TP', 'FP', 'Precision', 'Recall'], ['Threshold 0.5', '39', '13', '75%', '18%'], ['Threshold 0.35', '91', '43', '68%', '40%']], hl=[2]),
            P('Threshold 0.5 numbers are from the first label set (773 patches); 0.35 from the final 839.', C)]),
      card(3, 'Find why changes are missed', '135 real changes still missed (FN). Reason not known.',
           'Grouped every patch by tree cover (Sentinel-2 NDVI), slope and size, and compared which ones were missed.',
           '<b>Houses under trees are the reason.</b> 76% of misses were in green or dense-green patches. Slope and size were not the cause.',
           [Image(T + 's_tree.png', width=470, height=168)]),
      card(4, 'Add a monthly time-series', 'The model used the Nov–Mar median image. If trees grow back over the house, the change disappears in the median.',
           'Looked at each month separately (Oct 2024 – May 2026), to catch the moment the land was cleared before trees covered it. Combined with RF5 by <b>average</b>.',
           '41 more real changes, but 34 more false alarms. Lead said FP is too high.',
           [num([['Threshold 0.35', 'TP', 'FP', 'Precision', 'Recall'], ['RF5 alone', '91', '43', '68%', '40%'], ['RF5 + time-series (average)', '132', '77', '63%', '58%']])]),
      card(5, 'Add TP without adding FP', 'Average of the two models added too many false alarms.',
           'Changed to the <b>geometric mean</b>: score = √(RF5 × time-series). A patch is flagged only when <b>both</b> models agree; if one is unsure, the score stays low.',
           '<b>13 more real changes, no extra false alarms.</b> Also true when each village\'s threshold was chosen using only the other 4 villages.',
           [num([['Method', 'TP', 'FP', 'Precision', 'Recall'], ['RF5 alone (0.35)', '91', '43', '68%', '40%'], ['Time-series average (0.35)', '132', '77', '63%', '58%'],
                 ['Geo-mean (0.39)', '104', '42', '71%', '46%']], hl=[3])]),
      card(6, 'Try published methods', 'Maybe research methods can see what our model misses.',
           '<b>CCDC</b>: learns each pixel\'s normal seasonal pattern (2019–2024) and flags breaks. <b>NASA OPERA</b>: yearly map of vegetation disturbance.',
           'No improvement. Under tree canopy nothing changes at 10–30 m, so these methods also cannot see it.',
           [num([['Method', 'TP', 'FP'], ['Geo-mean', '104', '43'], ['Geo-mean + CCDC + OPERA', '101', '44']])]),
      card(7, 'Re-check the labels', 'Many misses and false alarms looked doubtful in the photos.',
           'Re-checked all 164 misses and false alarms by eye, without seeing scores. Repainted roof and building just outside the patch counted as no change.',
           '49 of 122 misses were not real changes. 13 of 42 false alarms were real changes.',
           [num([['With corrected labels', 'TP', 'FP', 'Precision', 'Recall'], ['RF5 alone (0.35)', '100', '34', '75%', '52%'], ['Geo-mean (0.39)', '117', '29', '80%', '61%']], hl=[2])]),
      card(8, 'Test on 5 new villages', 'All tuning was done on the hilly 5. Need proof it works elsewhere.',
           'Ran the same model, <b>no retraining</b>, on Vattamkulam, Puthuruthy, Keecherry, Thayyur and Vizhinjam (412 patches, 386 counted).',
           '<b>Same real changes, 21 fewer false alarms</b> than RF5. Precision is lower than 80% because the threshold was tuned on the hilly 5; 58% is the honest figure for new villages.',
           [Image(T + 's_new.png', width=430, height=160),
            num([['New 5 villages', 'TP', 'FP', 'Precision', 'Recall'], ['RF5 alone (0.35)', '63', '67', '48%', '70%'], ['Geo-mean (0.39)', '64', '46', '58%', '71%']], hl=[2])]),
      KeepTogether([Paragraph('Next steps', H2),
                    Paragraph('1. Make KML files with the geo-mean method.<br/>2. Retrain using the new 5 villages\' labels and test again on fresh villages.<br/>3. Use high-resolution images only for tree-covered patches, where 10 m data cannot see.', B)])]
SimpleDocTemplate(OUT, pagesize=landscape(A4), topMargin=30, bottomMargin=30, leftMargin=40, rightMargin=40, title='Hilly villages: step by step').build(E)
print('ok', OUT)
