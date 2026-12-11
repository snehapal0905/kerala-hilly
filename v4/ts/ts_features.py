"""Monthly time-series features per patch. Every value is patch minus its 20-80 m ring (cancels monsoon/haze),
compared with the patch's own BEFORE level (Oct 2024 - Mar 2025 median). Only months with >= 60% clear S2 pixels.
-> ts_features.csv"""
import os, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
P = pd.read_csv(os.path.join(H, 'ts_raw.csv'))
W = P.pivot_table(index=['key', 'month'], columns='region', values=['ndvi', 'bsi', 'bright', 'clear', 'vv', 'vh'])
W.columns = [f'{a}_{b}' for a, b in W.columns]; W = W.reset_index()
for b in ('ndvi', 'bsi', 'bright', 'vv', 'vh'): W['c_' + b] = W[b + '_patch'] - W[b + '_ring']
s2ok = W.clear_patch >= .6
for b in ('ndvi', 'bsi', 'bright'): W.loc[~s2ok, 'c_' + b] = np.nan
W['before'] = W.month <= '2025-03'; W['after'] = W.month >= '2025-04'; W['end'] = W.month >= '2025-11'
rows = []
for k, d in W.groupby('key'):
    b, a, e = d[d.before], d[d.after], d[d.end]; r = {'key': k}
    def base(c): return b[c].median()
    nd0, bs0, br0, vv0, vh0 = base('c_ndvi'), base('c_bsi'), base('c_bright'), base('c_vv'), base('c_vh')
    drop = nd0 - a.c_ndvi; bsj = a.c_bsi - bs0; brj = a.c_bright - br0
    r['ts_ndvi_drop'] = drop.max()                     # biggest fall in greenery in any month after Mar 2025
    r['ts_ndvi_drop2'] = drop.nlargest(2).iloc[-1] if drop.notna().sum() >= 2 else np.nan   # 2nd biggest (robust to one bad month)
    r['ts_bsi_jump'] = bsj.max()                       # biggest jump in bare soil
    r['ts_bright_jump'] = brj.max()                    # biggest jump in brightness
    r['ts_n_bare'] = int((drop > .10).sum())           # months with greenery down by > 0.10
    r['ts_end_drop'] = nd0 - e.c_ndvi.median()         # still less green at the end? (vs recovered)
    r['ts_recover'] = r['ts_ndvi_drop'] - r['ts_end_drop']
    r['ts_vv_jump'] = (a.c_vv - vv0).max(); r['ts_vh_jump'] = (a.c_vh - vh0).max()
    r['ts_vv_end'] = e.c_vv.median() - vv0; r['ts_vh_end'] = e.c_vh.median() - vh0
    r['ts_n_clear'] = int(a.c_ndvi.notna().sum())
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(os.path.join(H, 'ts_features.csv'), index=False); print(F.describe().round(3).to_string())
