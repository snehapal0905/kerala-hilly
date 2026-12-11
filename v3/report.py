import os, json, pandas as pd
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs')
ss = getSampleStyleSheet(); B = ParagraphStyle('b', parent=ss['BodyText'], fontSize=9.5, leading=13)
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=17, textColor=colors.HexColor('#1240e0')); H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=12.5, spaceBefore=8)
SM = ParagraphStyle('sm', parent=B, fontSize=7.5, leading=9.5)
CO = colors.HexColor('#1240e0'); ZN = colors.HexColor('#eef2ff'); HI = colors.HexColor('#fff1d6')
def T(df, widths=None, hl=None, fs=7.5):
    data = [[Paragraph(f'<b>{c}</b>', SM) for c in df.columns]] + [[Paragraph(str(v), SM) for v in r] for r in df.astype(str).values.tolist()]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#b8c2e0')), ('BACKGROUND', (0, 0), (-1, 0), ZN), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 1.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5)]
    for i in (hl or []): st.append(('BACKGROUND', (0, i + 1), (-1, i + 1), HI))
    t.setStyle(TableStyle(st)); return t
P = lambda s: Paragraph(s, B)
def flow():
    W, Hh = 500, 330; d = Drawing(W, Hh)
    box = [(10, 270, 150, 'Esri Wayback search: 147 villages with photo before (Oct 24-Apr 25) and after (Feb-May 26)'),
           (175, 270, 150, '5 villages picked (Kozhikode, Thrissur, Ernakulam), photos Feb 2025 and Apr 2026'),
           (340, 270, 150, 'GEE export per village, 10 m: DW built/trees per month, S2 bands, S1 VV/VH, slope, Open Buildings'),
           (340, 185, 150, 'Same-month DW change (Nov, Dec, Jan, Feb, Mar), minus village median drift'),
           (175, 185, 150, 'Candidate gate: base<0.35, rise>=0.10, >=2 valid months, patch>=3 px  ->  849 patches'),
           (10, 185, 150, 'Sample 240 random + Rule 3 passes = 255 patches; chips Esri before/after + S2'),
           (10, 100, 150, 'Visual label of all 255 on Esri photos: NEW, CLEARED, NO, UNSURE'),
           (175, 100, 150, 'Rules R0-R5 and 36 ML variants, leave-one-village-out test'),
           (340, 100, 150, 'Forward selection + drop-one + permutation -> 3 to 5 key features'),
           (175, 15, 150, 'Final: v3-RF5 and v3-LR3 scores for all 849 patches + web check page')]
    for x, y, w, t in box:
        d.add(Rect(x, y, w, 62, fillColor=ZN, strokeColor=CO, strokeWidth=1, rx=4, ry=4))
        words = t.split(); lines = ['']
        for wd in words:
            if len(lines[-1] + ' ' + wd) > 32: lines.append(wd)
            else: lines[-1] = (lines[-1] + ' ' + wd).strip()
        for i, l in enumerate(lines[:5]): d.add(String(x + 5, y + 50 - i * 10.5, l, fontSize=7.6))
    arr = [((160, 301), (175, 301)), ((325, 301), (340, 301)), ((415, 270), (415, 247)), ((340, 216), (325, 216)), ((175, 216), (160, 216)), ((85, 185), (85, 162)), ((160, 131), (175, 131)), ((325, 131), (340, 131)), ((415, 100), (250, 77))]
    for (a, b), (c, e) in arr:
        d.add(Line(a, b, c, e, strokeColor=CO, strokeWidth=1.2)); d.add(Polygon([c, e, c - 4 if c >= a else c + 4, e + 3, c - 4 if c >= a else c + 4, e - 3] if b == e else [c, e, c - 3, e + 4, c + 3, e + 4], fillColor=CO, strokeColor=CO))
    return d
R = pd.read_csv(os.path.join(O, 'res_rules.csv')); M = pd.read_csv(os.path.join(O, 'res_models.csv')); F = pd.read_csv(os.path.join(O, 'res_final.csv'))
S = pd.read_csv(os.path.join(O, 'res_stab.csv')); V = pd.read_csv(os.path.join(O, 'res_village.csv')); IMP = pd.read_csv(os.path.join(O, 'res_importance.csv')); DO = pd.read_csv(os.path.join(O, 'res_dropone.csv'))
FL = pd.read_csv(os.path.join(O, 'res_forward_Logistic.csv')); FR = pd.read_csv(os.path.join(O, 'res_forward_Random.csv')); L = pd.read_csv(os.path.join(O, 'labels_scored.csv'))
VG = json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']; SC = pd.read_csv(os.path.join(O, 'scores.csv'))
doc = SimpleDocTemplate(os.path.join(O, 'Change_Model_2025_2026_v3.pdf'), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm, title='Change model 2025 vs 2026 (v3)')
s = []
s += [Paragraph('New-building change model, 2025 vs 2026 (v3)', H1),
      P('Period 1 = Nov 2024 to Mar 2025. Period 2 = Nov 2025 to Mar 2026. Five Kerala villages that have real Esri high-resolution photos at both ends (Feb 2025 and Apr 2026). Every number below is checked against those photos. Test design is leave-one-village-out, so each score comes from a model that never saw that village.'),
      Spacer(1, 6), Paragraph('1. Main result', H2)]
f5 = F[F.model.str.startswith('v3-RF5') & ~F.model.str.contains('NEW')]; f3 = F[F.model.str.startswith('v3-LR3') & ~F.model.str.contains('NEW')]
rr = R[R['sample'] == 'all labelled'].set_index('method')
head = pd.DataFrame([
 ['Old Rule 3 (methodology PDF)', *rr.loc[[i for i in rr.index if i.startswith('R3 old')][0], ['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]],
 ['DW only, now >= 0.4', *rr.loc['R0 DW now >= 0.4 (DW only)', ['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]],
 ['v3-LR3 >= 0.6', *f3[f3.threshold == '0.6'].iloc[0][['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]],
 ['v3-LR3 >= 0.7', *f3[f3.threshold == '0.7'].iloc[0][['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]],
 ['v3-RF5 >= 0.5', *f5[f5.threshold == '0.5'].iloc[0][['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]],
 ['v3-RF5 >= 0.7', *f5[f5.threshold == '0.7'].iloc[0][['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]],
 ['v3-RF5 top 10', *f5[f5.threshold == 'top 10'].iloc[0][['flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall']]]],
 columns=['Method', 'Flagged', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall'])
s += [T(head, [150, 45, 35, 35, 35, 35, 50, 45], hl=[3, 5]),
      P('Tested = 234 photo-labelled patches (255 minus 21 unsure). Real change = 51 (23 new buildings, 28 land cleared for construction). v3-RF5 at 0.7 gives 72% precision with 13 true positives. Old Rule 3 gives 43% precision with 9 true positives. v3-LR3 at 0.6 keeps recall high (59%) with 53% precision.'),
      Paragraph('2. Data and periods', H2),
      T(pd.DataFrame([['Dynamic World V1', 'built, trees probability', 'monthly mean, Nov Dec Jan Feb Mar, each period', 'same-month change'],
                      ['Sentinel-2 SR harmonized', 'B2 B3 B4 B8 B11 B12', 'period median, Cloud Score+ cs_cdf >= 0.6', 'NDVI, NDBI, BSI, brightness change'],
                      ['Sentinel-1 GRD IW', 'VV, VH (dB)', 'period median', 'radar change'],
                      ['Open Buildings v3 + temporal 2023', 'old buildings', 'static', 'old building share, density'],
                      ['SRTM', 'slope', 'static', 'slope'],
                      ['Esri World Imagery Wayback', '0.3 to 0.6 m photo', 'Feb 2025 and Apr 2026', 'ground truth only']], columns=['Source', 'Bands', 'Composite', 'Used as']), [120, 95, 165, 120]),
      Spacer(1, 4),
      T(pd.DataFrame([[f['properties']['name'], f['properties']['district'], f['properties']['code'], f['properties']['before_date'], f['properties']['after_date'], int((SC.village == f['properties']['name']).sum()), int((L.village == f['properties']['name']).sum())] for f in VG],
                     columns=['Village', 'District', 'Code', 'Esri before', 'Esri after', 'Candidates', 'Checked']), [80, 70, 50, 70, 70, 60, 55]),
      P('Wayanad villages were dropped because Esri has no 2026 photo there except one small area. The after photo is April 2026, a few weeks after the Period 2 window ends.'),
      PageBreak(), Paragraph('3. Workflow', H2), flow(), Spacer(1, 6)]
s += [Paragraph('4. Rules (all tested)', H2),
      T(pd.DataFrame([['R0', 'DW built now >= 0.4'], ['R1', 'base < 0.3 and built now >= 0.3'], ['R2', 'base < 0.3 and same-month rise >= 0.15 in all 5 months'],
                      ['R3', 'Old rule from the methodology PDF: base < 0.30, drift-corrected rise >= 0.15, Feb rise >= 0.15, rise >= 0.15 in 2 of Jan-Mar, trees fall, patch >= 4 px'],
                      ['R3b', 'R3 but persistence over Nov-Mar (>= 3 of 5 months) in place of the Feb test'], ['R4', 'R3b plus Sentinel-2 bare or bright rise'], ['R5', 'R4 plus no old building inside']], columns=['Rule', 'Definition']), [40, 460]),
      Spacer(1, 4), T(R[['method', 'sample', 'flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'F1']].rename(columns={'method': 'Rule'}), [170, 60, 35, 25, 25, 25, 25, 40, 35, 30]),
      P('R2 flags nothing because no patch rises in all 5 months (November DW built is low in both years). R3 has good precision but finds only 9 of 51 changes. The S2 and old-building add-ons (R4, R5) did not change any flag on this sample.'),
      PageBreak(), Paragraph('5. Features (short list, 14 max)', H2),
      T(pd.DataFrame([['base', 'DW', 'median DW built, Period 1'], ['drise', 'DW', 'median same-month built rise minus village drift'], ['nrise', 'DW', 'months with rise >= 0.15 (of 5)'], ['feb', 'DW', 'Feb built rise minus drift'],
                      ['dtrees', 'DW', 'median trees change'], ['lpx', 'DW', 'log patch size'], ['d_ndvi', 'S2', 'NDVI change'], ['d_bsi', 'S2', 'bare soil index change'], ['d_bright', 'S2', 'mean visible+NIR brightness change'], ['d_ndbi', 'S2', 'NDBI change'],
                      ['d_vv', 'S1', 'VV dB change'], ['d_vh', 'S1', 'VH dB change'], ['old_in', 'Context', 'share of patch already covered by Open Buildings'], ['slope', 'Context', 'SRTM slope']], columns=['Feature', 'Group', 'Meaning']), [70, 60, 370]),
      Paragraph('6. Every model variant (leave-one-village-out)', H2),
      T(M[['features', 'model', 'threshold', 'PR_AUC', 'flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'F1']], [100, 75, 35, 35, 35, 25, 25, 25, 25, 40, 35, 30])]
s += [PageBreak(), Paragraph('7. Feature contribution', H2), P('Forward selection adds one feature at a time and keeps the one with the best PR-AUC. Drop-one removes each feature from the 14-feature forest. Permutation importance shuffles each feature in a forest fitted on all labels.'),
      KeepTogether([T(FL, [100, 40, 80, 60]), Spacer(1, 4), T(FR, [100, 40, 80, 60])]), Spacer(1, 4),
      T(DO.merge(IMP, on='feature'), [80, 90, 60, 80, 70]),
      P('Strongest features: Feb DW built rise, Sentinel-2 brightness change and Sentinel-1 VV change. More features did not help: 14-feature models scored PR-AUC 0.41 to 0.47, while 3 to 5 features scored 0.52 to 0.55.'),
      PageBreak(), Paragraph('8. Final compact models', H2),
      T(pd.DataFrame([['v3-LR3', 'L1 logistic regression, balanced', 'd_bright, feb, dtrees'], ['v3-RF5', 'Random forest 500 trees, leaf 3, balanced', 'd_bright, feb, base, old_in, d_vv'], ['v3-RF6', 'Random forest 500 trees, leaf 3, balanced', 'v3-RF5 + drise']], columns=['Model', 'Type', 'Features']), [60, 200, 240]),
      Spacer(1, 4), T(F[['model', 'threshold', 'PR_AUC', 'flagged', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'F1']], [185, 35, 35, 35, 25, 25, 25, 25, 40, 35, 30]),
      P('Rows marked NEW building only count only finished new buildings as positive. Most true positives are land cleared for construction, so the NEW-only precision is low (12 to 25%).'),
      Paragraph('9. Stability (10 seeds, two test schemes)', H2),
      T(S.groupby(['model', 'scheme'])[['PR_AUC', 'prec_05', 'rec_05', 'flag_05']].agg(['mean', 'min', 'max']).round(2).reset_index().set_axis(['Model', 'Scheme', 'PR-AUC mean', 'min', 'max', 'Prec@0.5 mean', 'min', 'max', 'Recall@0.5 mean', 'min', 'max', 'Flagged mean', 'min', 'max'], axis=1), [120, 50] + [24] * 12, fs=6.5),
      Paragraph('10. Per village (v3-RF5 at 0.5)', H2), T(V, [70, 40, 40, 30, 30, 30, 30, 45, 40, 30]),
      Paragraph('11. All 849 candidates scored by v3-RF5', H2),
      T(SC.groupby('village').score.apply(lambda x: pd.Series({'Candidates': len(x), '>= 0.5': int((x >= .5).sum()), '>= 0.6': int((x >= .6).sum()), '>= 0.7': int((x >= .7).sum())})).unstack().reset_index(), [90, 70, 60, 60, 60])]
s += [PageBreak(), Paragraph('12. Photo examples (Esri before | Esri after | S2 P1 | S2 P2)', H2)]
for tag, q in (('True positive', (L.rf5 >= .7) & L.label.isin(['NEW', 'CLEARED'])), ('False positive', (L.rf5 >= .5) & L.label.str.startswith('NO')), ('Missed', (L.rf5 < .3) & L.label.isin(['NEW', 'CLEARED']))):
    for _, r in L[q].sort_values('rf5', ascending=False).head(2).iterrows():
        s += [Paragraph(f'{tag}: {r.id} ({r.village}), label {r.label}, RF5 {r.rf5:.2f}', SM), Image(os.path.join(O, 'web', 'img', f'{r.id}.jpg'), width=500, height=123), Spacer(1, 4)]
s += [Paragraph('13. Limits', H2),
      P('The labelled sample is 234 patches with 51 positives, so each precision has a wide margin (about plus or minus 12 points at n = 40). Features were chosen on the same labels, so the compact models may look a little better than they will on new villages. Before photos in some villages are blurrier, so small changes were marked unsure. The after photo is April 2026, so a few changes may have happened after March 2026. Tree cutting and crop clearing are still the main false positives.'),
      Paragraph('14. Recommendation', H2),
      P('Use v3-RF5 at 0.7 as the high-confidence list (72% precision). Use v3-LR3 at 0.6 as the wider review list (53% precision, 59% recall). Both beat old Rule 3 on true positives. The next gain will come from more labelled villages, not from more features.')]
doc.build(s); print('ok')
