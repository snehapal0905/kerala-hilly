"""After the user decides the 67 UNSURE patches (hilly5_unsure_decisions.csv from unsure.html): recount RF5 at 0.35 per village,
no Unsure column. Patches the user leaves STILL UNSURE/blank are left out (count printed). -> Desktop/Hilly_Change_Check/kml_villages/RF5_results_0.35_final.{csv,xlsx}"""
import os, sys, pandas as pd
D = os.path.join(os.path.expanduser('~'), 'Desktop/Hilly_Change_Check'); O = os.path.join(D, 'kml_villages')
S = pd.read_csv(os.path.join(D, 'data/claude_labels_all_840.csv'))
U = pd.read_csv(sys.argv[1]).set_index('id').my_decision.fillna('')
S['final'] = [U.get(r.id, '') if r.claude_label == 'UNSURE' else r.claude_label for r in S.itertuples()]
S['final'] = S.final.replace({'': 'UNSURE'})
DIST = {'Maranalloor': 'Thiruvananthapuram', 'Puthoor': 'Kannur', 'Pilakkad': 'Thrissur', 'Velloor': 'Kottayam', 'Thirumittacode': 'Palakkad'}
K = S[S.final != 'UNSURE'].copy(); real = K.final.isin(['NEW', 'CLEARED'])
def row(v, d, t):
    f = d.rf5 >= t; r = real[d.index]; tp, fp, fn, tn = int((f & r).sum()), int((f & ~r).sum()), int((~f & r).sum()), int((~f & ~r).sum())
    return dict(Village=v, District=DIST.get(v, ''), Threshold=t, TP=tp, FP=fp, FN=fn, TN=tn, Precision=f'{100*tp/max(tp+fp,1):.0f}%', Recall=f'{100*tp/max(tp+fn,1):.0f}%')
E = pd.DataFrame([row(v, K[K.village == v], t) for v in list(DIST) + ['All 5'] for t in (.35, .5)] if False else
                 [row(v, K[K.village == v] if v != 'All 5' else K, t) for v in list(DIST) + ['All 5'] for t in (.35, .5)])
E.to_csv(os.path.join(O, 'RF5_results_0.35_final.csv'), index=False)
with pd.ExcelWriter(os.path.join(O, 'RF5_results_0.35_final.xlsx'), engine='openpyxl') as w:
    E.to_excel(w, index=False, sheet_name='RF5 threshold 0.35'); s = w.sheets['RF5 threshold 0.35']
    for c, wd in zip('ABCDEFGHI', (16, 20, 10, 7, 7, 7, 7, 10, 9)): s.column_dimensions[c].width = wd
S[['id', 'village', 'lon', 'lat', 'px', 'rf5', 'claude_label', 'final']].to_csv(os.path.join(D, 'data/labels_840_final.csv'), index=False)
print(E.to_string(index=False)); print('your decisions:', U.replace('', 'blank').value_counts().to_dict(), '| left out (still unsure/blank):', int((S.final == 'UNSURE').sum()))
