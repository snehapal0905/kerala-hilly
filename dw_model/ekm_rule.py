"""Apply the Ernakulam-pilot DW rule to the 5 Wayanad villages + compare with our rules.
NEW  : base<0.30 & now-base-drift>=0.15 & Feb26-Feb25-drift>=0.15 & same-month rise>=0.15 in >=2 of Jan/Feb/Mar
       & trees fall & patch >= 4 px (8-connected).   base/now = median of monthly MEAN built (Jan,Feb,Mar).
PENDING: base<0.30 & Nov26-Nov25-drift>=0.15 only (patch >= 4 px).
-> outputs/ekm/patches.csv, patches.geojson, blocks.csv, funnel.csv"""
import os, sys, json, numpy as np, pandas as pd, rasterio
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import shape, mapping
from shapely.ops import transform
from pyproj import Transformer
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data'); OUT = os.path.join(HERE, 'outputs', 'ekm'); os.makedirs(OUT, exist_ok=True)
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))
EN = json.load(open(os.path.join(DATA, 'ekm_bands.json'))); MN = json.load(open(os.path.join(DATA, 'monthly_bands.json')))
Y25 = json.load(open(os.path.join(DATA, 'extract_meta.json')))['bands']
CODE = {'Sulthanbathery': 'SBY', 'Kunnathidavaka': 'KTD', 'Edavaka': 'EDV', 'Purakkadi': 'PKD', 'Muttil South': 'MTS'}
rng = np.random.default_rng(42); P, FUN, BLK, feats = [], [], [], []
for f in vfc['features']:
    vn = f['properties']['village_name']; v = vn.replace(' ', '_')
    rd = lambda s: rasterio.open(os.path.join(DATA, '%s_%s.tif' % (v, s)))
    with rd('ekm') as r: E = r.read().astype('f4'); tr, crs = r.transform, r.crs
    with rd('monthly') as r: M = r.read().astype('f4')
    with rd('y2025') as r: A = r.read().astype('f4')
    with rd('y2026') as r: B = r.read().astype('f4')
    with rd('static') as r: ST = r.read().astype('f4')
    e = lambda n: E[EN.index(n)] / (1 if n.startswith('n_') else 250)
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    inside = ~geometry_mask([mapping(transform(to_utm, shape(f['geometry'])))], E.shape[1:], tr)
    def mon(cls, y, m):
        a = e('%s_%d_%02d' % (cls, y, m)).copy(); a[e('n_%d_%02d' % (y, m)) == 0] = np.nan; return a
    b = {(y, m): mon('built', y, m) for y in (2025, 2026) for m in (1, 2, 3, 11)}
    t = {(y, m): mon('trees', y, m) for y in (2025, 2026) for m in (1, 2, 3, 11)}
    with np.errstate(all='ignore'):
        base = np.nanmedian(np.stack([b[(2025, m)] for m in (1, 2, 3)]), 0); now = np.nanmedian(np.stack([b[(2026, m)] for m in (1, 2, 3)]), 0)
        tb = np.nanmedian(np.stack([t[(2025, m)] for m in (1, 2, 3)]), 0); tn = np.nanmedian(np.stack([t[(2026, m)] for m in (1, 2, 3)]), 0)
    ok = inside & np.isfinite(base) & np.isfinite(now)
    drift = float(np.nanmedian((now - base)[ok]))
    rise = now - base - drift; feb = b[(2026, 2)] - b[(2025, 2)] - drift
    hold = sum(np.nan_to_num(b[(2026, m)] - b[(2025, m)] - drift, nan=-9) >= 0.15 for m in (1, 2, 3))
    nov = b[(2026, 11)] - b[(2025, 11)] - drift
    s1 = ok & (base < 0.3); s2 = s1 & (rise >= 0.15); s3 = s2 & (np.nan_to_num(feb, nan=-9) >= 0.15); s4 = s3 & (hold >= 2); s5 = s4 & (tn < tb)
    lab, nl = ndimage.label(s5, structure=np.ones((3, 3))); sizes = ndimage.sum(s5, lab, range(1, nl + 1))
    keep = np.isin(lab, np.where(sizes >= 4)[0] + 1); lab = np.where(keep, lab, 0)
    pend = s1 & ~s5 & (np.nan_to_num(nov, nan=-9) >= 0.15); pl, pn = ndimage.label(pend, structure=np.ones((3, 3)))
    psz = ndimage.sum(pend, pl, range(1, pn + 1)); pend_px = np.isin(pl, np.where(psz >= 4)[0] + 1)
    FUN.append(dict(village=vn, drift=round(drift, 3), area_ha=round(ok.sum() * .01), base_lt_0_3_ha=round(s1.sum() * .01, 1), rise_0_15_ha=round(s2.sum() * .01, 1),
                    feb_check_ha=round(s3.sum() * .01, 1), lasts_2_of_3_ha=round(s4.sum() * .01, 1), trees_fall_ha=round(s5.sum() * .01, 1),
                    final_new_ha=round(keep.sum() * .01, 1), patches=int(len(np.unique(lab)) - 1), pending_nov_only_ha=round(pend_px.sum() * .01, 1)))
    # our rules (same pixel grid): A = 0.3 rule (y2025/y2026 medians), B = 0.2-0.3 band + Jan +15% check
    a = lambda arr, n, k: arr[Y25[k].index(n)]
    b25, b26, c25, c26 = a(A, 'built_2025', 'y2025'), a(B, 'built_2026', 'y2026'), a(A, 'crops_2025', 'y2025'), a(B, 'crops_2026', 'y2026')
    our03 = (b25 < .3) & (b26 >= .3) & (c26 < c25)
    was = (b25 >= .3) | ((b25 >= .2) & (c25 < .1))
    m = lambda n: M[MN.index(n)] / (1 if n.startswith('n_') else 250)
    ourjan = ~was & (b26 >= .3) & (c26 < c25) & (m('n_2025_01') >= 1) & (m('n_2026_01') >= 1) & (m('built_2026_01') >= 1.15 * m('built_2025_01') + 1e-6)
    onb = (a(ST, 'ob_v3', 'static') > 0) | (a(ST, 'ob_2023', 'static') >= .5)
    for k in range(1, nl + 1):
        mk = lab == k
        if not mk.any(): continue
        rr, cc = np.nonzero(mk); x, y = rasterio.transform.xy(tr, rr.mean(), cc.mean()); lo, la = to_ll(x, y)
        i = len([p for p in P if p['village'] == vn]) + 1; pid = '%s-%03d' % (CODE[vn], i)
        r_ = float(np.median(rise[mk])); f_ = float(np.median(feb[mk]))
        conf = 'High' if (r_ >= .25 and f_ >= .25) else ('Low' if r_ < .18 else 'Medium')
        P.append(dict(id=pid, village=vn, lon=round(lo, 6), lat=round(la, 6), area_m2=int(mk.sum() * 100), base_built=round(float(np.median(base[mk])), 2),
                      now_built=round(float(np.median(now[mk])), 2), rise=round(r_, 2), feb_rise=round(f_, 2), trees_base=round(float(np.median(tb[mk])), 2),
                      trees_now=round(float(np.median(tn[mk])), 2), confidence=conf, on_old_building_frac=round(float(onb[mk].mean()), 2),
                      our_0_3_rule_flags=bool(our03[mk].any()), our_jan_rule_flags=bool(ourjan[mk].any())))
        for geom, val in shapes(mk.astype('u1'), mask=mk, transform=tr):
            feats.append(dict(type='Feature', properties={'id': pid, 'village': vn}, geometry=mapping(transform(to_ll, shape(geom)))))
    # random 100 m blocks (10x10 px) fully inside village with valid data
    H, W = ok.shape; n_b = 0
    while n_b < 20:
        r0, c0 = rng.integers(0, H - 10), rng.integers(0, W - 10)
        if not ok[r0:r0 + 10, c0:c0 + 10].all(): continue
        x, y = rasterio.transform.xy(tr, r0 + 4.5, c0 + 4.5); lo, la = to_ll(x, y); n_b += 1
        corners = [to_ll(*rasterio.transform.xy(tr, rr_, cc_, offset='ul')) for rr_, cc_ in ((r0, c0), (r0, c0 + 10), (r0 + 10, c0 + 10), (r0 + 10, c0))]
        BLK.append(dict(block='%s-B%02d' % (CODE[vn], n_b), village=vn, lon=round(lo, 6), lat=round(la, 6), corners=json.dumps([[round(p[0], 6), round(p[1], 6)] for p in corners]),
                        ekm_rule_detects=bool((lab[r0:r0 + 10, c0:c0 + 10] > 0).any()), ekm_pending=bool(pend_px[r0:r0 + 10, c0:c0 + 10].any()),
                        our_0_3_rule_detects=bool(our03[r0:r0 + 10, c0:c0 + 10].any()), our_jan_rule_detects=bool(ourjan[r0:r0 + 10, c0:c0 + 10].any())))
pd.DataFrame(P).to_csv(os.path.join(OUT, 'patches.csv'), index=False); pd.DataFrame(BLK).to_csv(os.path.join(OUT, 'blocks.csv'), index=False)
pd.DataFrame(FUN).to_csv(os.path.join(OUT, 'funnel.csv'), index=False)
json.dump(dict(type='FeatureCollection', features=feats), open(os.path.join(OUT, 'patches.geojson'), 'w'))
fu = pd.DataFrame(FUN); print(fu.to_string()); print(fu.sum(numeric_only=True).to_string())
p = pd.DataFrame(P); print(p.groupby('village').agg(n=('id', 'size'), ha=('area_m2', lambda s: s.sum() / 1e4)).to_string())
print(p.confidence.value_counts().to_string()); print('our0.3 flags', p.our_0_3_rule_flags.mean(), 'ourjan', p.our_jan_rule_flags.mean(), 'on old bldg mean', p.on_old_building_frac.mean())
b = pd.DataFrame(BLK); print(b[['ekm_rule_detects', 'ekm_pending', 'our_0_3_rule_detects', 'our_jan_rule_detects']].sum().to_string())
