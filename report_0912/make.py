import sys; sys.path.insert(0, 'C:/Users/Sneha/Downloads/wayanad_final/v4/miss')
from load import *
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RI
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
M = 'C:/Users/Sneha/Downloads/wayanad_final/v4/miss/'; EC = 'C:/Users/Sneha/Downloads/wayanad_final/econ/'
d = load()
def cnt(s, t):
    f = d[s] >= t; tp = ((d.y == 1) & f).sum(); fp = ((d.y == 0) & f).sum(); return tp, fp, 226 - tp, len(d) - 226 - fp
ss = getSampleStyleSheet(); H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=16, spaceAfter=4)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=12.5, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle('p', parent=ss['BodyText'], fontSize=9.8, leading=13.5); S = ParagraphStyle('s', parent=P, fontSize=8.3, leading=10.5, textColor=colors.HexColor('#555555'))
TC = ParagraphStyle('tc', parent=P, fontSize=8.2, leading=10.2)
def T(rows, w, hl=None):
    rows = [[Paragraph(str(c), TC) for c in r] for r in rows]
    t = Table(rows, colWidths=w, hAlign='LEFT', repeatRows=1)
    st = [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef5')), ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#bbbbbb')),
          ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]
    if hl: st.append(('BACKGROUND', (0, hl), (-1, hl), colors.HexColor('#e6f4e6')))
    t.setStyle(TableStyle(st)); return t
pc = lambda a, b: f'{100 * a / b:.0f}%'
rows = [['Model', 'Threshold', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall']]
for nm, s, t in [('RF5 (current)', 'rf5', .35), ('RF5 + time-series', 'comb', .35), ('RF5 + time-series', 'comb', .40), ('RF5 + time-series', 'comb', .43), ('RF5 + time-series', 'comb', .44), ('RF5 + time-series', 'comb', .45)]:
    tp, fp, fn, tn = cnt(s, t); rows.append([nm, t, tp, fp, fn, tn, pc(tp, tp + fp), pc(tp, 226)])
E = [Paragraph('Hilly villages: research update', H1),
     Paragraph('Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode. 839 patches counted (final labels), 226 real changes. 9 Dec 2026.', S),
     Paragraph('Summary', H2),
     Paragraph('1. <b>More true positives without more false positives:</b> RF5 + time-series at threshold 0.44 gives TP 93 and FP 40, against TP 91 and FP 43 for RF5 at 0.35. This is better on both counts, but the gain is small.<br/>'
               '2. <b>Why the gain is small:</b> 76% of missed changes are under tree cover, where 10 m satellite data cannot see small new houses. Thresholds, new algorithms and building-context features do not fix this.<br/>'
               '3. <b>What could make a real difference:</b> finer imagery. Free: ISRO LISS-IV (5.8 m, small gain expected). Free from mid-2026: NISAR L-band radar (sees through canopy). Sub-metre (Cartosat) is free only for government bodies; otherwise paid.<br/>'
               '4. <b>Other ways to measure economic momentum in Kerala hill villages:</b> tourism (homestays and resorts), plantation change, new roads, MGNREGA demand and building permits, alongside new buildings.', P),
     Paragraph('Part A. Reducing misses without adding false positives', H2),
     T(rows, [40*mm, 20*mm, 14*mm, 14*mm, 14*mm, 14*mm, 20*mm, 18*mm], hl=5),
     Paragraph('RF5 + time-series score = (RF5 + ExtraTrees on monthly Sentinel-1/2 features) / 2. The threshold was chosen on these 5 villages, so it should be confirmed on new hilly villages.', S),
     Paragraph('<b>Result:</b> at 0.43 the false positives stay at 43 and TP rises by 6. At 0.44, TP rises by 2 and FP falls by 3. Lower thresholds find many more changes but also add false positives (0.35: +41 TP, +34 FP).', P),
     Paragraph('<b>How time-series differs from RF5:</b> RF5 compares two 5-month blocks (Nov 2024-Mar 2025 vs Nov 2025-Mar 2026), each reduced to one median image (about 30 Sentinel-2 and 12 Sentinel-1 images per block). The 7 months in between are not used. '
               'Time-series compares every month from Apr 2025 to May 2026 with the before level, so it can catch the month when trees were cleared even if the site looks green again later.', P)]
E += [PageBreak(), Paragraph('Part B. Why the model misses changes: tree cover', H2),
      Paragraph('Recall by tree cover before the change (Sentinel-2 NDVI). Where land was open, RF5 finds 80% of real changes; under dense trees only 8%. Of 135 misses, 102 (76%) are in green or dense green areas. '
                'Slope and patch size are not the cause: steep patches have the best recall.', P),
      RI(M + 'c1.png', width=165*mm, height=80*mm), RI(M + 'c2.png', width=165*mm, height=56*mm),
      Paragraph('<b>Why:</b> a Sentinel-2 pixel is 10 m x 10 m. A small roof inside a coconut or rubber garden covers part of a pixel, and the trees still dominate it. For missed changes, brightness change is 0.006, almost the same as 0.005 for patches with no change (0.023 for found changes).', P)]
E += [Paragraph('Part C. Fixes tested', H2),
      T([['Method', 'Result'],
         ['Lower threshold only in green areas (fair test: chosen on 4 villages, applied to the 5th)', 'No real gain. RF5: +10 TP but +13 FP.'],
         ['Building-context features (Open Buildings 2016-2023 nearby, neighbouring patches)', 'Slightly worse. AP 0.626 vs 0.641 (difference is significant).'],
         ['Monthly time-series (Sentinel-1/2)', 'Helped. AP 0.57 to 0.64; biggest gain in dense green (AP 0.23 to 0.40).'],
         ['Earlier: 167 model and feature combinations, CNNs, satellite embeddings, logistic model', 'None clearly better than RF5.']], [95*mm, 80*mm]),
      Paragraph('AP (Average Precision) measures how well the model ranks real changes above non-changes across all thresholds; 1.0 is perfect.', S),
      Paragraph('Part D. Data that could make a real difference', H2),
      T([['Data', 'Resolution', 'Cost / access', 'Expected gain'],
         ['ISRO LISS-IV (Bhoonidhi)', '5.8 m, Green/Red/NIR (false colour)', 'Free, needs account', 'Small. Roof becomes ~2 pixels, but canopy still hides it.'],
         ['NISAR L-band radar', '~10 m', 'Free (ASF), data from Jun 2026', 'Large for future years: L-band sees through canopy. Not usable for 2025.'],
         ['Planet NICFI', '4.7 m, monthly', 'Free sign-up; not in our GEE; India coverage unclear', 'Medium, if available.'],
         ['Cartosat (ISRO)', '0.3-2.5 m', 'Free only for government bodies', 'Large: roofs visible directly.'],
         ['Commercial (Maxar, Pleiades)', '0.3-0.5 m', 'Paid', 'Large.']], [40*mm, 38*mm, 45*mm, 52*mm]),
      Paragraph('<b>Suggestion:</b> if the project qualifies as a government body, Cartosat is the best option. Otherwise budget for sub-metre imagery for green areas only, or use NISAR for 2026 onwards.', P)]
E += [PageBreak(), Paragraph('Part E. Other ways to measure economic momentum in Kerala hill villages (exploration only)', H2),
      Paragraph('Kerala hill villages (Western Ghats) have dense tree cover, monsoon clouds and landslides. Their economy rests on plantations, tourism, Gulf remittances and quarrying. Much new housing is remittance-funded, so house counts alone do not show local growth.', P), Spacer(1, 3),
      T([['Signal', 'Useful?', 'Why / source'],
         ['New buildings (our model)', 'Partly', 'Main signal, but misses most changes under trees.'],
         ['Tourism: homestays, resorts', 'Yes, high', 'Main local income in Wayanad and Idukki. OSM / Google, Kerala Tourism homestay lists.'],
         ['Plantation change', 'Yes', 'New or replanted = growth; abandoned or plantation-to-plot = shift. Sentinel-2 time-series.'],
         ['New roads', 'Yes', 'Roads drive growth in hills. Sentinel-1/2, public PMGSY data.'],
         ['Quarries and landslides', 'Yes (to separate)', 'Must be detected so they are not counted as construction; landslides are a setback signal.'],
         ['MGNREGA demand', 'Yes', 'Public, panchayat level.'],
         ['K-SMART building permits', 'Yes, if access', 'All Kerala panchayats since Apr 2025; no bulk download found, needs a request.'],
         ['Night lights (VIIRS)', 'Broad trend only', '500 m pixels, coarse for small hill villages.'],
         ['SHRUG / Census 2011', 'For checking', 'Free village-level data to validate any index.']], [45*mm, 27*mm, 103*mm]),
      Paragraph('Quick look on the 5 villages (feasibility only):', P),
      RI(EC + 'ntl.png', width=160*mm, height=68*mm), RI(EC + 'ob.png', width=160*mm, height=68*mm),
      Paragraph('Night lights rose 2.0x to 5.7x (2016-2025); part may be LED street lights. Building count rose 53-75% (2016-2023), with year-to-year noise. Both differ between villages, so they can help rank villages.', S),
      Paragraph('Questions for discussion', H2),
      Paragraph('1. Should we confirm RF5 + time-series at 0.44 on 3-4 new hilly villages?<br/>2. Is the project eligible for Cartosat as a government body, or is there budget for high-resolution imagery?<br/>'
                '3. For economic momentum: which signals to try first (suggested: tourism, plantation change, roads), and can we request K-SMART permit data?', P)]
SimpleDocTemplate('C:/Users/Sneha/Desktop/Hilly_Research_Update_9Dec.pdf', pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=15*mm, bottomMargin=15*mm,
                  title='Hilly villages: research update').build(E); print('ok')
