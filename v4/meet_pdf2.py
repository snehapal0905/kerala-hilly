import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
T = 'C:/Users/Sneha/AppData/Local/Temp/'
OUT = 'C:/Users/Sneha/OneDrive/Desktop/Hilly_Meeting_Simple.pdf'
def tpfp(fn, title, rows):
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=150); x = range(len(rows)); w = .38
    ax.bar([i - w / 2 for i in x], [r[1] for r in rows], w, color='#2f7d55', label='TP (real changes found)')
    ax.bar([i + w / 2 for i in x], [r[2] for r in rows], w, color='#b4441f', label='FP (false alarms)')
    for i, r in enumerate(rows):
        ax.text(i - w / 2, r[1] + 1, r[1], ha='center', fontsize=11, fontweight='bold'); ax.text(i + w / 2, r[2] + 1, r[2], ha='center', fontsize=11, fontweight='bold')
    ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows], fontsize=10); ax.set_title(title, fontsize=11); ax.legend(fontsize=9, frameon=False); ax.set_yticks([])
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(T + fn); plt.close(fig)
tpfp('p1.png', 'Hilly 5 villages (839 patches)', [('RF5 alone (0.35)', 91, 43), ('New method (0.39)', 104, 42)])
tpfp('p2.png', '5 new hilly villages, never seen by the model', [('RF5 alone (0.35)', 63, 67), ('New method (0.39)', 64, 46)])
fig, ax = plt.subplots(figsize=(7, 2.6), dpi=150); cats = ['Open area', 'Light trees', 'Trees', 'Dense trees']; v = [80, 58, 21, 8]
ax.barh(cats[::-1], v[::-1], color=['#b4441f', '#b4441f', '#2f7d55', '#2f7d55'])
for i, x in enumerate(v[::-1]): ax.text(x + 1, i, f'{x}%', va='center', fontsize=11, fontweight='bold')
ax.set_title('Share of real changes found by RF5, by tree cover', fontsize=11); ax.set_xticks([]); ax.set_xlim(0, 100)
for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(T + 'p3.png'); plt.close(fig)
S = getSampleStyleSheet()
H = ParagraphStyle('h', parent=S['Title'], fontSize=20, leading=24)
H2 = ParagraphStyle('h2', parent=S['Heading2'], fontSize=15, spaceBefore=12, textColor=colors.HexColor('#0f3b2e'))
B = ParagraphStyle('b', parent=S['BodyText'], fontSize=12, leading=17)
BIG = ParagraphStyle('big', parent=B, fontSize=13, leading=18, backColor=colors.HexColor('#fff1b3'), borderPadding=6, spaceBefore=6, spaceAfter=6)
def tab(d, hi):
    t = Table(d, hAlign='LEFT')
    t.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), .4, colors.grey), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3b2e')), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                           ('FONTSIZE', (0, 0), (-1, -1), 11), ('ALIGN', (1, 0), (-1, -1), 'CENTER'), ('BACKGROUND', (0, hi), (-1, hi), colors.HexColor('#fff1b3')), ('FONTNAME', (0, hi), (-1, hi), 'Helvetica-Bold')]))
    return t
sec = lambda *x: KeepTogether(list(x))
E = [Paragraph('Hilly villages: more real changes, fewer false alarms', H),
     Paragraph('Hilly 5 villages: Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode', B),
     sec(Paragraph('1. The problem from yesterday', H2),
         Paragraph('RF5 + time-series at 0.35 found <b>41 more real changes</b>, but also gave <b>34 more false positives</b>.', B),
         Paragraph('Goal: add real changes (TP) without adding false positives (FP).', BIG)),
     sec(Paragraph('2. The fix: both models must agree', H2),
         Paragraph('Score = &radic;(RF5 &times; time-series). Instead of averaging the two models, multiply them and take the square root.', B),
         Paragraph('A patch is flagged only when <b>both</b> models agree. If one model is unsure, the score stays low, so the extra false positives go away.', B)),
     sec(Paragraph('3. Result on the hilly 5 villages (839 patches)', H2), Image(T + 'p1.png', width=470, height=188),
         tab([['', 'TP', 'FP'], ['RF5 alone (0.35)', '91', '43'], ['New method (0.39)', '104', '42']], 2),
         Paragraph("<b>13 more real changes, no extra false positives.</b> Fair check: each village's threshold was picked using the other 4 villages. Same result.", BIG)),
     sec(Paragraph('4. Re-checked the labels by eye', H2),
         Paragraph('Out of 122 "misses", <b>49 were not real changes</b> (repainted roofs, building outside the patch, or no change).', B),
         tab([['With corrected labels', 'TP', 'FP', 'Precision', 'Recall'], ['New method (0.39)', '117', '29', '80%', '61%']], 1)),
     sec(Paragraph('5. Blind test: 5 new hilly villages', H2),
         Paragraph('Vattamkulam, Puthuruthy, Keecherry, Thayyur, Vizhinjam (412 patches). The model was <b>not retrained</b> and had never seen these villages.', B),
         Image(T + 'p2.png', width=470, height=188),
         tab([['', 'TP', 'FP', 'Precision', 'Recall'], ['RF5 alone (0.35)', '63', '67', '48%', '70%'], ['New method (0.39)', '64', '46', '58%', '71%']], 2),
         Paragraph('<b>Same real changes, 21 fewer false positives.</b> The method works on new villages too.', BIG)),
     sec(Paragraph('6. Why precision is 80% on hilly 5 but 58% on new villages', H2),
         Paragraph('The 0.39 threshold was chosen on the hilly 5, so <b>80% is optimistic</b>. <b>58% is the honest number</b> for new villages.', B)),
     sec(Paragraph('7. Why some changes are still missed', H2), Image(T + 'p3.png', width=470, height=175),
         Paragraph('Most misses are <b>small houses under trees</b>. At 10 m resolution the house is not visible. More than 160 model and feature combinations and published methods did not do better.', B),
         Paragraph('The limit is the satellite data, not the model.', BIG)),
     sec(Paragraph('8. Next steps', H2),
         Paragraph("1. Make KML files with the new method.<br/>2. Retrain using the new 5 villages' labels and test again.<br/>3. Use high-resolution images only for tree-covered patches.", B))]
SimpleDocTemplate(OUT, pagesize=A4, topMargin=34, bottomMargin=34, leftMargin=48, rightMargin=48, title='Hilly villages update').build(E)
print('ok', OUT)
