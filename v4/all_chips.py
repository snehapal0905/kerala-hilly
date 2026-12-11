"""Esri before/after chips for ALL 840 hilly candidates that do not have them yet."""
import os, sys, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.argv = ['x']; H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(H, 'hill', 'chips.py')).read()
src = src[:src.index('def job(r)')].replace("H = os.path.dirname(os.path.abspath(__file__))", f"H = r'{os.path.join(H, 'hill')}'")
src = src.replace("S = pd.read_csv(os.path.join(O, 'sample.csv'))", "")
g = {}; exec(src, g)
CH = os.path.join(H, 'hill', 'outputs', 'chips')
P = pd.read_csv(os.path.join(H, 'report', 'hill_preds.csv'))
U = [r for _, r in P.iterrows() if not (os.path.exists(os.path.join(CH, f'{r.id}_b.jpg')) and os.path.exists(os.path.join(CH, f'{r.id}_a.jpg')))]
print('to fetch', len(U), flush=True)
def job(r):
    p = g['VP'][r.village]
    for rid, s in ((p['before_rid'], 'b'), (p['after_rid'], 'a')):
        for t in range(3):
            try: g['esri'](r.id, rid, s); break
            except Exception as e: err = e
with ThreadPoolExecutor(8) as ex: list(ex.map(job, U))
miss = [r.id for _, r in P.iterrows() if not os.path.exists(os.path.join(CH, f'{r.id}_a.jpg')) or not os.path.exists(os.path.join(CH, f'{r.id}_b.jpg'))]
print('missing after', len(miss), miss[:10])
