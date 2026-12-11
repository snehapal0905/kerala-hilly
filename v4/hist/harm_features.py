"""CCDC-style features (idea from Zhu & Woodcock CCDC; Google/USGS land change monitoring).
For each patch and band (patch minus its 20-80 m ring): fit a seasonal harmonic model on its OWN history Jan 2019 - Mar 2025
  y = a0 + a1*t + c1 cos(2pi m/12) + s1 sin(2pi m/12) + c2 cos(4pi m/12) + s2 sin(4pi m/12)
then compare every month Apr 2025 - May 2026 with what the model expected: z = (observed - expected) / RMSE.
So a patch is judged against its own normal seasonal behaviour (monsoon, plantation cycles), not one fixed baseline.
Logical construction rules (DLR construction-stage study): vegetation falls -> bare soil / brightness rises -> radar rises and becomes stable.
-> harm_features.csv (hm_*)"""
import os, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); V4 = os.path.dirname(H)
R = pd.concat([pd.read_csv(os.path.join(H, 'hist_raw.csv')), pd.read_csv(os.path.join(V4, 'ts', 'ts_raw.csv'))], ignore_index=True)
W = R.pivot_table(index=['key', 'month'], columns='region', values=['ndvi', 'bsi', 'bright', 'clear', 'vv', 'vh'])
W.columns = [f'{a}_{b}' for a, b in W.columns]; W = W.reset_index()
for b in ('ndvi', 'bsi', 'bright', 'vv', 'vh'): W['c_' + b] = W[b + '_patch'] - W[b + '_ring']
for b in ('ndvi', 'bsi', 'bright'): W.loc[W.clear_patch < .6, 'c_' + b] = np.nan
W['yr'] = W.month.str[:4].astype(int); W['mo'] = W.month.str[5:7].astype(int); W['t'] = (W.yr - 2019) + (W.mo - .5) / 12
W['fit'] = W.month <= '2025-03'; W['aft'] = W.month >= '2025-04'; W['end'] = W.month >= '2025-11'
SIGN = {'ndvi': -1, 'bsi': 1, 'bright': 1, 'vv': 1, 'vh': 1}   # direction expected for construction
FLOOR = {'ndvi': .02, 'bsi': .02, 'bright': .005, 'vv': .5, 'vh': .5}
def design(t, m): return np.c_[np.ones_like(t), t, np.cos(2 * np.pi * m / 12), np.sin(2 * np.pi * m / 12), np.cos(4 * np.pi * m / 12), np.sin(4 * np.pi * m / 12)]
rows = []
for k, d in W.groupby('key'):
    r = {'key': k}; Z = {}
    for b, sg in SIGN.items():
        f = d[d.fit & d['c_' + b].notna()]; a = d[d.aft]
        if len(f) < 12 or a['c_' + b].notna().sum() < 2:
            for nm in ('zpeak', 'zend', 'nsig', 'rmse'): r[f'hm_{b}_{nm}'] = np.nan
            Z[b] = pd.Series(np.nan, index=a.index); continue
        X = design(f.t.values, f.mo.values); coef, *_ = np.linalg.lstsq(X, f['c_' + b].values, rcond=None)
        rmse = max(np.sqrt(np.mean((f['c_' + b].values - X @ coef) ** 2)), FLOOR[b])
        pred = design(a.t.values, a.mo.values) @ coef; z = sg * (a['c_' + b].values - pred) / rmse; Z[b] = pd.Series(z, index=a.index)
        e = z[a.end.values]
        r[f'hm_{b}_zpeak'] = np.nanmax(z); r[f'hm_{b}_zend'] = np.nanmedian(e) if np.isfinite(e).any() else np.nan
        r[f'hm_{b}_nsig'] = int(np.nansum(z > 2)); r[f'hm_{b}_rmse'] = rmse
    # construction sequence rule: a month where greenery is clearly below normal (z>2), and AFTER it bare/bright or radar stays above normal
    a = d[d.aft].sort_values('month'); zn, zs = Z['ndvi'].reindex(a.index).values, np.fmax(Z['bsi'].reindex(a.index).values, Z['bright'].reindex(a.index).values)
    zr = Z['vv'].reindex(a.index).values; seq = 0
    if np.isfinite(zn).any():
        idx = np.where(zn > 2)[0]
        if len(idx):
            i0 = idx[0]; later_s = zs[i0:]; later_r = zr[i0:]
            seq = int(np.nansum(later_s > 1.5) >= 2) + int(np.nanmedian(later_r[-6:]) > 1 if np.isfinite(later_r[-6:]).any() else 0)
    r['hm_seq'] = seq
    # radar stability: buildings are stable scatterers -> VV varies less month to month after construction than before
    vb = d[d.fit & (d.month >= '2023-04')]['c_vv']; va = d[d.end]['c_vv']
    r['hm_vv_stab'] = (vb.std() / va.std()) if va.notna().sum() >= 3 and va.std() > 0 else np.nan
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(os.path.join(H, 'harm_features.csv'), index=False); print(F.describe().T.round(3).to_string())
