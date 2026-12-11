import os, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
E = pd.read_csv('outputs/fn_rf5_fair.csv'); E = E[E.Test == 'all 5 villages']
short = {'RF5 deployed (Test 1 labels, 234)': 'RF5 now\n(Test 1 labels)', 'RF5 same 5 features, retrained 19 villages (no Pilakkad)': 'RF5 retrained\n19 villages',
         'RF5 same 5 features, 19 villages, miss costs 3x': 'RF5 retrained\n+ miss costs 3x', 'RF new 5 features (d_bright, lpx, bsi1, old_near, d_ndbi), 19 villages': 'RF new 5\nfeatures'}
E['m'] = E.Model.map(short)
out = os.path.join(os.path.expanduser('~'), 'Desktop', 'Thrissur5_RF5_FN_Reduction.pdf')
with PdfPages(out) as pdf:
    f = plt.figure(figsize=(11.7, 8.3)); f.text(.05, .93, 'Reducing missed changes (FN) with a simple RF5 model', fontsize=20, weight='bold', color='#12357a')
    f.text(.05, .885, 'Test: 5 neighbouring hilly villages, Thrissur (Arangottukara, Pallur, Thalassery, Pilakkad, Varavoor). 168 checked patches, 44 real changes.', fontsize=11)
    f.text(.05, .86, 'Before photo 3 Feb 2025, after photo 5 May 2026. No test village is used in training.', fontsize=11)
    ax = f.add_axes([.07, .12, .55, .68]); s = E[E.Thr == .5]
    x = range(len(s)); ax.bar([i - .2 for i in x], s.FN, .4, color='#ffa500', label='FN (missed)'); ax.bar([i + .2 for i in x], s.FP, .4, color='#d6262f', label='FP (false alarm)')
    for i, r in zip(x, s.itertuples()): ax.text(i - .2, r.FN + .5, r.FN, ha='center'); ax.text(i + .2, r.FP + .5, r.FP, ha='center')
    ax.set_xticks(list(x)); ax.set_xticklabels(s.m); ax.set_title('Threshold 0.5: missed vs false alarms'); ax.legend(); ax.set_ylabel('patches')
    t = ('Main finding\n\n• Same 5 RF5 features, only retrained on more\n  villages (19 instead of Test 1 only):\n  FN 27 → 17, recall 39% → 61%,\n  precision stays about 50%.\n\n'
         '• Swapping features did not help once the\n  test village was removed from training.\n\n• "Miss costs 3x" catches 1 more change\n  but adds 13 false alarms.\n\n'
         '• Lowering threshold to 0.4 / 0.3 cuts FN\n  more, but false alarms rise fast.\n\nRecommendation: retrain RF5 on all labelled\nvillages and keep threshold 0.5.')
    f.text(.66, .78, t, fontsize=11, va='top', family='DejaVu Sans'); pdf.savefig(f); plt.close(f)
    f = plt.figure(figsize=(11.7, 8.3)); f.text(.05, .94, 'Full results table (all 5 villages, 168 patches)', fontsize=16, weight='bold', color='#12357a')
    ax = f.add_axes([.03, .05, .94, .85]); ax.axis('off')
    T = E[['m', 'Thr', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall']].copy(); T['m'] = T.m.str.replace('\n', ' '); T['Precision'] = (T.Precision * 100).round().astype(int).astype(str) + '%'; T['Recall'] = (T.Recall * 100).round().astype(int).astype(str) + '%'
    tb = ax.table(cellText=T.values, colLabels=['Model', 'Threshold', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall'], loc='upper center', cellLoc='center', colWidths=[.3, .09, .07, .07, .07, .07, .1, .1])
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.6)
    for (r, c), cell in tb.get_celld().items():
        if r == 0: cell.set_facecolor('#dfe8f7')
        elif T.iloc[r - 1].m.startswith('RF5 retrained 19') and T.iloc[r - 1].Thr == .5: cell.set_facecolor('#fff1d6')
    pdf.savefig(f); plt.close(f)
print(out)
