"""
Tests for the proposed two suggestions (5 pilot villages, months Jan/Feb/Mar/Nov).
 Test 1  "built 0.2-0.3 in 2025 + low crops = already built": grid over lower bound and crop cut-off,
         scored against Google Open Buildings v3 footprints (buildings that existed before 2025).
 Test 2  effect on NEW built: old rule vs the proposed existing rule.
 Test 3  month options: (1) median of months, (2) change in each month, (3) median + strong-month check.
Scoring for "new": share of new pixels sitting on an Open Buildings footprint (cannot be new -> false alarm),
and how many of 5 known real new buildings / construction sites are caught (within 20 m).
Usage: python rule_tests.py  -> outputs/rule_tests.xlsx
"""
import os, json, numpy as np, pandas as pd, rasterio
from rasterio.features import geometry_mask
from shapely.geometry import shape, mapping
from shapely.ops import transform
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__)); DATA, OUT = os.path.join(HERE, 'data'), os.path.join(HERE, 'outputs')
cols = ['village', 'lat', 'lon', 'built_2025', 'built_2026', 'crops_2025', 'crops_2026', 'trees_2025', 'trees_2026',
        'ob_v3', 'ob_2023', 'valid', 'h3_r11']
px = pd.read_csv(os.path.join(OUT, 'pixel_table.csv.gz'), usecols=cols)
print('pixels', len(px))

# ---- attach per-month bands (same grid + same inside-mask order as dw_table.py) ----
names = json.load(open(os.path.join(DATA, 'monthly_bands.json')))
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))
parts = []
for f in vfc['features']:
    v = f['properties']['village_name'].replace(' ', '_')
    with rasterio.open(os.path.join(DATA, '%s_y2025.tif' % v)) as ref:
        tr, crs, shp = ref.transform, ref.crs, (ref.height, ref.width)
    with rasterio.open(os.path.join(DATA, '%s_monthly.tif' % v)) as src:
        assert (src.height, src.width) == shp and src.transform == tr, 'grid mismatch ' + v
        a = src.read()
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    inside = ~geometry_mask([mapping(transform(to_utm, shape(f['geometry'])))], shp, tr)
    rr, cc = np.nonzero(inside)
    parts.append(pd.DataFrame({n: a[i][rr, cc] for i, n in enumerate(names)}))
mo = pd.concat(parts, ignore_index=True)
assert len(mo) == len(px)
for n in names:
    px[n] = mo[n].values / (1.0 if n.startswith('n_') else 250.0)
px = px[px.valid].reset_index(drop=True)
b25, b26, c25, c26 = px.built_2025, px.built_2026, px.crops_2025, px.crops_2026
onb = (px.ob_v3 > 0) | (px.ob_2023 >= 0.5)            # pixel on a building that existed before 2025
print('valid pixels', len(px), '| on pre-2025 building footprint: %.1f%%' % (100 * onb.mean()))

# ---- known real new buildings / construction (photo-checked) ----
KNOWN = [('WYD-00438 Kunnathidavaka new building', 11.536231, 76.023561),
         ('WYD-24822 Muttil South new building', 11.628997, 76.135806),
         ('WYD-27998 Purakkadi new building', 11.687885, 76.161771),
         ('S11 Kunnathidavaka construction site', 11.538740, 76.020653),
         ('S20 Muttil South possible new house', 11.624753, 76.156618)]
near = []
for _, la, lo in KNOWN:
    d = np.hypot((px.lat - la) * 111000, (px.lon - lo) * 111000 * np.cos(np.radians(la)))
    near.append(np.where(d <= 20)[0] if la != 11.624753 and la != 11.538740 else np.where(d <= 45)[0])  # hex-centre points: hex radius

def score(name, new, note=''):
    n = int(new.sum())
    hits = [bool(new.iloc[ix].any()) for ix in near]
    return {'rule': name, 'new_pixels': n, 'new_ha': round(n * 0.01, 1),
            'on_old_building_%': round(100 * onb[new].mean(), 1) if n else 0,
            'known_new_caught_of_5': sum(hits), 'which_caught': ', '.join(k[0].split()[0] for k, h in zip(KNOWN, hits) if h),
            'note': note}

# =============== Test 1: existing built with the proposed 0.2-0.3 + low crops ===============
t1 = []
def ex_score(name, ex):
    p = onb[ex].mean(); r = ex[onb].mean()
    t1.append({'existing_rule': name, 'pixels': int(ex.sum()), 'precision_on_footprints_%': round(100 * p, 1),
               'recall_of_footprints_%': round(100 * r, 1), 'F1': round(2 * p * r / (p + r), 3)})
base_ex = (b25 >= 0.3) & (c25 < 0.2)
ex_score('current: built>=0.3 & crops<0.2', base_ex)
for lo in (0.15, 0.20, 0.25):
    band = (b25 >= lo) & (b25 < 0.3)
    for cl in (0.05, 0.10, 0.15, 0.20):
        ex_score('proposed: + built %.2f-0.30 & crops<%.2f' % (lo, cl), base_ex | (band & (c25 < cl)))
# the band itself vs the area average (is the 0.2-0.3 band really built?)
band_only = []
for lo in (0.15, 0.20, 0.25):
    for cl in (0.05, 0.10, 0.20, 1.0):
        m = (b25 >= lo) & (b25 < 0.3) & (c25 < cl) & ~base_ex
        band_only.append({'band': 'built %.2f-0.30, crops<%s' % (lo, cl if cl < 1 else 'any'), 'pixels': int(m.sum()),
                          'on_footprint_%': round(100 * onb[m].mean(), 1),
                          'times_area_average': round(onb[m].mean() / onb.mean(), 1)})
t1 = pd.DataFrame(t1); band_only = pd.DataFrame(band_only)
best = t1.iloc[1:].sort_values('F1', ascending=False).iloc[0]
print(t1.to_string()); print(band_only.to_string())

# =============== Test 2: new built with old vs the proposed existing rule ===============
LO, CL = 0.20, 0.10                      # the proposed suggested band; crop cut-off checked in Test 1
ex_d = base_ex | ((b25 >= LO) & (b25 < 0.3) & (c25 < CL))
was_built = ex_d | (b25 >= 0.3)          # anything already built-looking in 2025 cannot be "new"
t2 = [score('A. current rule (2025<0.3, 2026>=0.3, crops fall)', (b25 < 0.3) & (b26 >= 0.3) & (c26 < c25)),
      score('B. 0.2-0.3 + crops<0.1 counted as built in 2025', ~was_built & (b26 >= 0.3) & (c26 < c25)),
      score('C. B + trees-or-crops fall (Wayanad plantations = trees)',
            ~was_built & (b26 >= 0.3) & (((c25 + px.trees_2025) - (c26 + px.trees_2026)) > 0.05)),
      score('D. strict: 2025<0.1, 2026>=0.35', (b25 < 0.1) & (b26 >= 0.35))]
t2 = pd.DataFrame(t2); print(t2.to_string())

# =============== Test 3: month options (all on top of the proposed 2025 rule) ===============
M = [1, 2, 3, 11]
B = {(y, m): px['built_%d_%02d' % (y, m)] for y in (2025, 2026) for m in M}
N = {(y, m): px['n_%d_%02d' % (y, m)] for y in (2025, 2026) for m in M}
ok = {m: (N[(2025, m)] >= 1) & (N[(2026, m)] >= 1) for m in M}
base_new = ~was_built & (b26 >= 0.3)                                    # option 1 core (no crop test)
opt1 = base_new & (c26 < c25)
t3 = [score('Opt 1: median of Jan-Feb-Mar-Nov', opt1)]
up = {m: ok[m] & ((B[(2026, m)] - B[(2025, m)]) >= 0.10) for m in M}
n_ok = sum(ok[m].astype(int) for m in M); n_up = sum(up[m].astype(int) for m in M)
for k in (2, 3):
    t3.append(score('Opt 2: built rose >=0.10 in >=%d of the clear months (+ median>=0.3)' % k,
                    base_new & (n_up >= k)))
t3.append(score('Opt 2b: built rose in EVERY clear month (>=2 months)', base_new & (n_ok >= 2) & (n_up == n_ok)))
for m, mn in ((2, 'Feb'), (1, 'Jan'), (3, 'Mar')):
    for kind in ('abs', 'rel'):
        chk = (B[(2026, m)] - B[(2025, m)] >= 0.15) if kind == 'abs' else (B[(2026, m)] >= 1.15 * B[(2025, m)] + 1e-6)
        lab = '+0.15 absolute' if kind == 'abs' else '+15% relative'
        t3.append(score('Opt 3: median + %s 2026 vs %s 2025 %s' % (mn, mn, lab), opt1 & ok[m] & chk,
                        'clear in both years: %.0f%% of pixels' % (100 * ok[m].mean())))
t3 = pd.DataFrame(t3); print(t3.to_string())

# per-month clear coverage (answers "why is Feb weak?")
cov = pd.DataFrame([{'month': mn, 'pixels_clear_2025_%': round(100 * (N[(2025, m)] >= 1).mean(), 1),
                     'pixels_clear_2026_%': round(100 * (N[(2026, m)] >= 1).mean(), 1),
                     'median_clear_looks_2025': N[(2025, m)].median(), 'median_clear_looks_2026': N[(2026, m)].median(),
                     'clear_in_both_%': round(100 * ok[m].mean(), 1),
                     'noise_on_old_buildings (median |change|)': round((B[(2026, m)] - B[(2025, m)])[onb & ok[m]].abs().median(), 3)}
                    for m, mn in zip(M, ['Jan', 'Feb', 'Mar', 'Nov'])])
print(cov.to_string())

with pd.ExcelWriter(os.path.join(OUT, 'rule_tests.xlsx')) as xw:
    t1.to_excel(xw, sheet_name='T1_existing_rule', index=False); band_only.to_excel(xw, sheet_name='T1b_band_check', index=False)
    t2.to_excel(xw, sheet_name='T2_new_rule', index=False); t3.to_excel(xw, sheet_name='T3_month_options', index=False)
    cov.to_excel(xw, sheet_name='month_coverage', index=False)
    pd.DataFrame(KNOWN, columns=['known_site', 'lat', 'lon']).to_excel(xw, sheet_name='known_new_sites', index=False)
print('saved outputs/rule_tests.xlsx')
