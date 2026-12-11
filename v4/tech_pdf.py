"""Formal technical report: RF5 -> time-series -> geo-mean final model, all results. -> Desktop/Kerala_Hilly_Model_Technical_Report.pdf"""
import warnings; warnings.filterwarnings('ignore')
import json, joblib, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
M = 'C:/Users/Sneha/Downloads/wayanad_final/final_model_geo/'; T = 'C:/Users/Sneha/AppData/Local/Temp/'
OUT = 'C:/Users/Sneha/OneDrive/Desktop/Kerala_Hilly_Model_Technical_Report.pdf'
DARK, GREEN, RED, YEL = '#0f3b2e', '#2f7d55', '#b4441f', '#fff1b3'
cfg = json.load(open(M + 'config.json'))
rf = joblib.load(M + 'rf5.joblib'); gi5 = dict(zip(cfg['rf5_features'], np.mean([m.feature_importances_ for m in rf], 0)))
et = joblib.load(M + 'ts_et.joblib').steps[-1][1]; gits = dict(zip(cfg['ts_features'], et.feature_importances_))

def hbar(fn, d, title, col):
    k = sorted(d, key=d.get); fig, ax = plt.subplots(figsize=(7, .38 * len(k) + .9), dpi=150)
    ax.barh(k, [d[x] for x in k], color=col)
    for i, x in enumerate(k): ax.text(d[x] + max(d.values()) * .01, i, f'{d[x]:.3f}', va='center', fontsize=9)
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.tick_params(axis='y', labelsize=9)
    for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(T + fn); plt.close(fig); return .38 * len(k) + .9
h1 = hbar('t_rf5.png', gi5, 'RF5: share of tree splits per feature (Gini importance, sums to 1)', GREEN)
h2 = hbar('t_ts.png', gits, 'Time-series ExtraTrees: Gini importance (sums to 1)', RED)
def tpfp(fn, rows, title):
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=150); x = range(len(rows)); w = .38
    ax.bar([i - w / 2 for i in x], [r[1] for r in rows], w, color=GREEN, label='TP'); ax.bar([i + w / 2 for i in x], [r[2] for r in rows], w, color=RED, label='FP')
    for i, r in enumerate(rows):
        ax.text(i - w / 2, r[1] + 1, r[1], ha='center', fontsize=10, fontweight='bold'); ax.text(i + w / 2, r[2] + 1, r[2], ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows], fontsize=8.5); ax.set_yticks([]); ax.legend(frameon=False, fontsize=9); ax.set_title(title, fontsize=10)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(T + fn); plt.close(fig)
tpfp('t_h5.png', [('RF5 0.5*', 39, 13), ('RF5 0.35', 91, 43), ('RF5+TS mean 0.35', 132, 77), ('RF5+TS mean 0.40', 110, 54), ('Geo-mean 0.39', 104, 42)], 'Hilly 5 villages, 839 patches (*773-patch first label set)')

S = getSampleStyleSheet()
H = ParagraphStyle('h', parent=S['Title'], fontSize=20, leading=24, alignment=0, textColor=colors.HexColor(DARK))
H1 = ParagraphStyle('h1', parent=S['Heading1'], fontSize=15, leading=19, spaceBefore=10, textColor=colors.HexColor(DARK))
H2 = ParagraphStyle('h2', parent=S['Heading2'], fontSize=12, leading=15, spaceBefore=6)
B = ParagraphStyle('b', parent=S['BodyText'], fontSize=10, leading=14, spaceAfter=4)
C = ParagraphStyle('c', parent=B, fontSize=9, leading=12, spaceAfter=0)
CH = ParagraphStyle('ch', parent=C, textColor=colors.white, fontName='Helvetica-Bold')
KEY = ParagraphStyle('k', parent=B, backColor=colors.HexColor(YEL), borderPadding=6, spaceBefore=6, spaceAfter=8)
P = lambda t, s=C: Paragraph(str(t), s)
def tbl(rows, widths=None, hl=()):
    t = Table([[P(c, CH) for c in rows[0]]] + [[P(c) for c in r] for r in rows[1:]], colWidths=widths, hAlign='LEFT', repeatRows=1)
    st = [('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#9aa9a1')), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(DARK)), ('VALIGN', (0, 0), (-1, -1), 'TOP')]
    st += [('BACKGROUND', (0, r), (-1, r), colors.HexColor(YEL)) for r in hl]
    t.setStyle(TableStyle(st)); return t
def conf(rows, hl=()):
    out = [['Model / threshold', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'Accuracy']]
    for name, tp, fp, fn, tn in rows:
        n = tp + fp + fn + tn
        out.append([name, tp, fp, fn, tn, f'{100 * tp / (tp + fp):.0f}%', f'{100 * tp / (tp + fn):.0f}%', f'{100 * (tp + tn) / n:.0f}%'])
    return tbl(out, [170, 38, 38, 38, 40, 58, 50, 58], hl)

E = [Paragraph('Detection of New Built-up Areas in Hilly Villages of Kerala, 2025 to 2026', H),
     Paragraph('Technical report: RF5 model, monthly time-series extension and final geometric-mean model. 10 December 2026.', B),
     Paragraph('<b>Summary.</b> The final model combines a 5-feature random forest (RF5) with an ExtraTrees model on 12 monthly time-series features, using the geometric mean of the two scores and a threshold of 0.39. On the five hilly study villages it detects 13 more real changes than RF5 at an equal false-positive count. On five new hilly villages, not used in development, it keeps the same true positives as RF5 with 21 fewer false positives (precision 58%, recall 71%). Most remaining misses are small buildings under tree canopy, which 10 m satellite data cannot resolve.', KEY),
     Paragraph('1. Objective and study area', H1),
     Paragraph('Identify every location in a village where a new building was constructed or land was cleared for construction between the 2025 and 2026 dry seasons, using free satellite data that can be scaled to all of Kerala.', B),
     tbl([['Village set', 'Villages', 'Patches', 'Use'],
          ['Hilly 5', 'Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode', '840 (839 labelled)', 'Development, threshold selection'],
          ['Tests 1-3', '15 villages across Kerala', '680 labelled', 'RF5 training (Test 1), time-series training'],
          ['New hilly 5', 'Vattamkulam, Puthuruthy, Keecherry, Thayyur, Vizhinjam (Part)', '412 (386 labelled)', 'Blind test, no retraining']], [70, 230, 85, 125]),
     Paragraph('2. Data sources', H1),
     tbl([['Data', 'Provider', 'Resolution', 'Why it is used'],
          ['Dynamic World V1', 'Google', '10 m', 'Monthly probability of built-up and trees: main change signal'],
          ['Sentinel-2 SR + Cloud Score+', 'ESA / Google', '10 m', 'Brightness, NDVI, bare-soil index; clear pixels only (CS+ >= 0.6)'],
          ['Sentinel-1 GRD (VV, VH)', 'ESA', '10 m', 'Radar backscatter rises with walls and roofs; unaffected by cloud'],
          ['Open Buildings v3 and Temporal 2023', 'Google', 'Polygons / 4 m', 'Buildings that already existed, to avoid re-flagging them'],
          ['Copernicus DEM GLO-30', 'ESA', '30 m', 'Slope, used to select hilly villages'],
          ['Census village boundaries', 'Census of India', 'Polygons', 'Village outlines'],
          ['Esri World Imagery Wayback', 'Esri', 'Sub-metre', 'Ground truth: before ~Feb 2025, after ~Apr-May 2026']], [120, 70, 60, 260]),
     Paragraph('Periods: before = Nov 2024 to Mar 2025, after = Nov 2025 to Mar 2026, compared month to month. The village-wide median change (drift) is subtracted so that haze or seasonal greening of the whole village is not counted as change. Processing: Google Earth Engine and Python (scikit-learn).', B),
     Paragraph('3. Candidate generation', H1),
     Paragraph('A pixel becomes a candidate when: built-up probability before &lt; 0.35; rise after drift &gt;= 0.10; at least 2 valid months; connected group of at least 3 pixels (one patch). The gate is deliberately loose so that the model, not the gate, makes the decision. Every patch is then scored by the model and compared with the Esri photos (judged only inside the patch outline; NEW and CLEARED count as change; repainted roof, building outside the outline and no change count as NO).', B),
     PageBreak(),
     Paragraph('4. The RF5 model', H1),
     tbl([['Setting', 'Value'], ['Algorithm', 'Random forest (scikit-learn RandomForestClassifier)'], ['Trees', '500 per forest, 5 forests with different seeds, scores averaged'],
          ['min_samples_leaf', '3'], ['max_features', 'sqrt'], ['class_weight', 'balanced (real changes are the minority class)'], ['Missing values', 'Set to 0'],
          ['Training data', 'Test 1: 234 labelled patches (51 change, 183 no change) in Kuttiadi, Kizhakkoth, Kiralur, Mookkannoor, Manjapra'],
          ['Output', 'Score 0-1 = share of trees voting "change"']], [130, 380]),
     Paragraph('4.1 Features', H2),
     tbl([['Feature', 'Definition', 'Source', 'Why'],
          ['feb', 'Rise in built-up probability, Feb 2026 minus Feb 2025, minus village drift', 'Dynamic World', 'February is the clearest month in Kerala, so construction is most visible'],
          ['d_bright', 'Change in mean visible reflectance (B2,B3,B4), after minus before', 'Sentinel-2', 'Cleared soil and new roofs are brighter than vegetation'],
          ['d_vv', 'Change in radar VV backscatter (dB), after minus before', 'Sentinel-1', 'Walls and roofs reflect radar strongly; works through cloud'],
          ['base', 'Built-up probability in the before period', 'Dynamic World', 'Already built places rarely have new construction; limits false positives'],
          ['old_in', 'Share of patch covered by existing buildings', 'Open Buildings', 'Stops old houses being flagged because of repaint or shadow']], [55, 175, 75, 205]),
     Paragraph('4.2 Feature importance ("weights")', H2),
     Paragraph('A random forest has no single weight per feature. Two standard measures are reported. Gini importance (from the saved model) is the share of all tree splits that use the feature, weighted by how much each split separates change from no change; it sums to 1. Permutation importance (measured during development) is the drop in accuracy when the feature\'s values are shuffled.', B),
     Image(T + 't_rf5.png', width=420, height=h1 * 60),
     tbl([['Feature', 'Gini importance', 'Permutation importance']] + [[f, f'{gi5[f]:.3f}', p] for f, p in [('feb', '0.072'), ('d_bright', '0.043'), ('d_vv', '0.011'), ('base', '0.011'), ('old_in', '0.006')]], [100, 110, 130]),
     Paragraph('d_vv has a small permutation value but caused the largest loss when it was removed from the model, because it carries radar information that no other feature has.', B),
     Paragraph('4.3 Threshold', H2),
     Paragraph('A patch is flagged when its score is at or above the threshold. Thresholds 0.7, 0.6 and 0.5 were used in Tests 1 to 3; 0.35 was adopted for hilly villages because 0.5 missed most changes.', B),
     Spacer(1, 4),
     Paragraph('5. RF5 results', H1),
     Paragraph('5.1 Test 1 (training villages, leave-one-village-out; 234 patches, 51 change)', H2),
     conf([('Rule 3 (hand rule)', 9, 12, 42, 171), ('RF5 >= 0.5', 20, 20, 31, 163), ('RF5 >= 0.7', 13, 5, 38, 178)], (3,)),
     Paragraph('5.2 Test 2 (new villages, model not retrained; 237 patches, 76 change)', H2),
     conf([('Rule 3', 5, 6, 71, 155), ('RF5 >= 0.5', 36, 34, 40, 127), ('RF5 >= 0.6', 19, 10, 57, 151), ('RF5 >= 0.7', 8, 3, 68, 158)], (4,)),
     Paragraph('5.3 Test 3 (new villages, model not retrained; 209 patches, 50 change)', H2),
     conf([('Rule 3', 2, 4, 48, 155), ('RF5 >= 0.5', 23, 13, 27, 146), ('RF5 >= 0.6', 12, 6, 38, 153), ('RF5 >= 0.7', 9, 3, 41, 156)], (4,)),
     Paragraph('5.4 Hilly 5 villages', H2),
     conf([('RF5 >= 0.7 (773 patches, first labels)', 13, 1, 199, 560), ('RF5 >= 0.5 (773 patches, first labels)', 39, 13, 173, 548), ('RF5 >= 0.35 (839 patches, final labels)', 91, 43, 135, 570)], (3,)),
     Paragraph('RF5 is precise on hilly villages but misses most changes (recall 6-40%). Lowering the threshold to 0.35 gave the best balance and was sent to the lead.', B),
     Paragraph('5.5 Alternatives compared', H2),
     Paragraph('14 model types x 12 feature sets (167 combinations) and 2 CNNs on photo chips were trained on 680 labels and tested on the hilly 5; a second benchmark of 12 models x 9 feature sets used leave-one-village-out over 19 villages. No model was significantly better than RF5 (bootstrap confidence intervals included zero). RF-21 (21 features) reached 87 TP / 28 FP at 0.5 but was rejected as too complex to scale; logistic regression models did not beat RF5 at 0.35.', B),
     Paragraph('6. Cause of missed changes: tree cover', H1),
     tbl([['Tree cover before change (Sentinel-2 NDVI)', 'Real changes', 'Found by RF5 0.35', 'Found by RF5 + time-series'], ['Open (<= 0.45)', '41', '80%', '85%'], ['Light green (0.45-0.55)', '60', '58%', '70%'], ['Green (0.55-0.65)', '100', '21%', '28%'], ['Dense green (> 0.65)', '25', '8%', '20%']], [190, 80, 100, 140]),
     Paragraph('102 of 135 misses (76%) were in green or dense-green patches. Slope and patch size were not the cause. Under canopy a new roof is not visible at 10 m, and trees regrowing over a cleared plot hide the change in a 5-month median.', B),
     Spacer(1, 4),
     Paragraph('7. Monthly time-series model', H1),
     Paragraph('<b>Why:</b> the RF5 features use the median of Nov-Mar, which hides a clearing if vegetation grows back. The time-series looks at every month from Oct 2024 to May 2026 separately and records the largest change, to catch the moment of clearing. <b>How:</b> monthly Sentinel-2 (NDVI, bare-soil index, brightness; months with >= 60% clear pixels) and Sentinel-1 (VV, VH) for each patch and a 20-80 m ring around it. Each value is patch minus ring (cancels monsoon and haze), compared with the patch\'s own before level (median Oct 2024 - Mar 2025).', B),
     tbl([['Feature', 'Definition', 'Gini imp.']] + [[f, d, f'{gits[f]:.3f}'] for f, d, _ in [
         ('ts_ndvi_drop', 'Largest monthly fall in greenness after Mar 2025', ''), ('ts_ndvi_drop2', 'Second-largest fall (robust to one bad month)', ''),
         ('ts_bsi_jump', 'Largest monthly jump in bare-soil index', ''), ('ts_bright_jump', 'Largest monthly jump in brightness', ''),
         ('ts_n_bare', 'Number of months with greenness down by more than 0.10', ''), ('ts_end_drop', 'Greenness loss still present at the end (Nov 2025 - May 2026)', ''),
         ('ts_recover', 'How much greenness came back (largest drop minus end drop)', ''), ('ts_vv_jump', 'Largest monthly rise in radar VV', ''),
         ('ts_vh_jump', 'Largest monthly rise in radar VH', ''), ('ts_vv_end', 'Radar VV change at the end', ''), ('ts_vh_end', 'Radar VH change at the end', ''),
         ('ts_n_clear', 'Number of clear months available', '')]], [85, 345, 60]),
     Paragraph('Model: ExtraTrees, 500 trees, min_samples_leaf 3, max_features sqrt, class_weight balanced, missing values filled with the median. Trained on 1,519 labels (Tests 1-3 and the hilly 5 with corrected labels); when scoring the hilly 5 during development, each village was scored by a model trained without it.', B),
     Image(T + 't_ts.png', width=420, height=h2 * 60),
     Paragraph('8. Combining RF5 and time-series', H1),
     Paragraph('<b>Average</b> (RF5 + TS) / 2 added real changes but also many false positives, which the lead found unacceptable. <b>Geometric mean</b> score = sqrt(RF5 x TS) is high only when both models are high; if either is low the score drops. This keeps the extra true positives that both models agree on and removes those only one model supports. Threshold 0.39 was chosen on the hilly 5 so that false positives do not exceed RF5 at 0.35.', B),
     Image(T + 't_h5.png', width=470, height=183),
     conf([('RF5 >= 0.35', 91, 43, 135, 570), ('RF5 + TS mean >= 0.35', 132, 77, 94, 536), ('RF5 + TS mean >= 0.40', 110, 54, 116, 559), ('Geo-mean >= 0.39 (final)', 104, 42, 122, 571)], (4,)),
     tbl([['Geo-mean threshold', 'TP', 'FP'], ['0.39', '104', '42'], ['0.42', '92', '36'], ['0.45', '84', '30']], [120, 50, 50]),
     Paragraph('<b>Fair test:</b> for each village the threshold was chosen on the other four, with FP capped at RF5\'s. Result TP 104 / FP 43 against RF5 89 / 43. Bootstrap: TP +13 (95% CI +4 to +22), FP 0 (-9 to +9). <b>Independent check</b> on the 10 Test 2-3 villages (446 labels): average precision 0.627 vs 0.548 for RF5; at the same thresholds RF5 0.35 gave 76 TP / 71 FP, geo-mean 0.39 gave 80 TP / 64 FP.', B),
     Spacer(1, 4),
     Paragraph('9. Methods tested without improvement', H1),
     tbl([['Method', 'Idea', 'Result vs geo-mean (104 TP / 43 FP, AP 0.632)'],
          ['CCDC-style harmonic baseline', 'Fit each pixel\'s normal seasonal curve 2019-2024; flag breaks; construction sequence rule; radar stability', 'No gain'],
          ['NASA OPERA DIST-ANN', 'Annual vegetation-disturbance product from Landsat + Sentinel-2 (30 m)', 'No gain'],
          ['TS + harmonic + OPERA', 'All combined', '101 TP / 44 FP, AP 0.637'],
          ['Context features', 'Open Buildings Temporal 2016-23, neighbouring candidates', 'Worse (AP 0.626 vs 0.641)'],
          ['Green-aware threshold, patch-size filter', 'Separate rules for green or small patches', 'No real gain; traded TP for FP ~1:1'],
          ['Retraining both parts on corrected labels', 'Tuning grid with final labels', '115 TP / 35 FP vs 118 / 32: not kept']], [130, 220, 160]),
     Paragraph('10. Label correction', H1),
     Paragraph('All 164 misses and false positives of the geo-mean model on the hilly 5 were re-checked by eye without seeing scores. 49 of 122 misses were not real changes (18 repainted roofs, 10 built outside the patch, 21 no change); 13 of 42 false positives were real changes. Results with corrected labels:', B),
     conf([('RF5 >= 0.35', 100, 34, 92, 613), ('Geo-mean >= 0.39', 117, 29, 75, 618)], (2,)),
     Paragraph('These figures are optimistic because the 0.39 threshold was selected on the same villages.', B),
     Paragraph('11. Blind test on five new hilly villages', H1),
     Paragraph('Next five villages by mean slope not used before (5.6 to 7.4 degrees). Model applied without retraining. 412 candidates; 56 new, 34 cleared, 296 no change, 26 unsure (excluded); 386 counted, 90 real changes. Labels from Esri photos, made without seeing scores.', B),
     conf([('RF5 >= 0.5', 41, 23, 49, 273), ('RF5 >= 0.35', 63, 67, 27, 229), ('Geo-mean >= 0.39 (final)', 64, 46, 26, 250)], (3,)),
     tbl([['Village (geo-mean 0.39)', 'TP', 'FP', 'FN', 'TN', 'Precision'], ['Vattamkulam', '50', '26', '13', '96', '66%'], ['Vizhinjam (Part)', '5', '3', '6', '80', '62%'],
          ['Puthuruthy', '2', '2', '1', '21', '50%'], ['Keecherry', '2', '3', '6', '19', '40%'], ['Thayyur', '5', '12', '0', '34', '29%']], [150, 45, 45, 45, 45, 70]),
     Paragraph('Average precision: geo-mean 0.662, RF5 0.563. The geo-mean keeps RF5\'s true positives and removes 21 false positives. Precision falls from 80% to 58% because the threshold was tuned on the hilly 5; 58% precision and 71% recall is the expected performance on new villages. Labels for these villages have not yet been independently verified; Thayyur and Puthuruthy after-photos are hazy.', B),
     Paragraph('12. Conclusions and next steps', H1),
     Paragraph('1. RF5 is the best simple model; the geometric mean with a monthly time-series model adds real changes without adding false positives, and holds on unseen villages.<br/>2. The remaining limit is 10 m resolution under tree canopy, confirmed by every alternative tested.<br/>3. Next: KML outputs with the geo-mean method; verify the new-village labels and retrain the time-series model on all labelled villages, then test on fresh villages; use high-resolution imagery only for tree-covered patches.', B),
     Paragraph('Glossary: TP = flagged and real change; FP = flagged, no change; FN = real change not flagged; TN = not flagged, no change. Precision = TP/(TP+FP). Recall = TP/(TP+FN). Accuracy = (TP+TN)/all. AP (average precision) = ranking quality over all thresholds.', C)]
def foot(c, d):
    c.setFont('Helvetica', 8); c.setFillColor(colors.grey); c.drawString(40, 20, 'Kerala built-up change detection, hilly villages'); c.drawRightString(555, 20, f'Page {d.page}')
SimpleDocTemplate(OUT, pagesize=A4, topMargin=36, bottomMargin=36, leftMargin=42, rightMargin=42, title='Kerala hilly model technical report').build(E, onFirstPage=foot, onLaterPages=foot)
print('ok', OUT, {k: round(v, 3) for k, v in gi5.items()})
