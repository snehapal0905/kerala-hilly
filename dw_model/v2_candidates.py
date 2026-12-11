"""v2 step 1+2: lenient candidates + per-patch Kerala features for a year pair.
usage: python v2_candidates.py 2023 2025 Edavaka Muttil_South Purakkadi   -> outputs/v2/cand_2023_2025.csv (+ .geojson)
       python v2_candidates.py 2025 2026                                  -> all 5 villages
Candidate = base built < 0.35 and drift-corrected Jan-Mar built rise >= 0.10, 8-connected patch >= 3 px (lenient: the scorer does the cutting)."""
import os, sys, json, numpy as np, pandas as pd, rasterio
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import shape, mapping
from shapely.ops import transform
from pyproj import Transformer
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data'); OUT = os.path.join(HERE, 'outputs', 'v2'); os.makedirs(OUT, exist_ok=True)
y0, y1 = int(sys.argv[1]), int(sys.argv[2]); only = sys.argv[3:]
BN = json.load(open(os.path.join(DATA, 'v2_bands.json')))
CODE = {'Sulthanbathery': 'SBY', 'Kunnathidavaka': 'KTD', 'Edavaka': 'EDV', 'Purakkadi': 'PKD', 'Muttil South': 'MTS'}
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson'))); rows, feats = [], []
for f in vfc['features']:
    vn = f['properties']['village_name']; v = vn.replace(' ', '_')
    if only and v not in only: continue
    R = lambda s: rasterio.open(os.path.join(DATA, '%s_v2_%s.tif' % (v, s)))
    with R(str(y0)) as r: A = r.read().astype('f4'); tr, crs = r.transform, r.crs
    with R(str(y1)) as r: B = r.read().astype('f4')
    with R('static') as r: S = r.read().astype('f4')
    a = lambda n: A[BN['v2_%d' % y0].index(n)]; b = lambda n: B[BN['v2_%d' % y1].index(n)]; s = lambda n: S[BN['v2_static'].index(n)]
    P = lambda arr: arr / 250.
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform; to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    inside = ~geometry_mask([mapping(transform(to_utm, shape(f['geometry'])))], A.shape[1:], tr)
    ok = inside & (a('n_dw') > 0) & (b('n_dw') > 0)
    base, now = P(a('p_built')), P(b('p_built'))
    drift = float(np.median((now - base)[ok])); rise = now - base - drift
    mrise = np.stack([P(b('built_m%d' % m)) - P(a('built_m%d' % m)) - drift for m in (1, 2, 3)])
    cand = ok & (base < 0.35) & (rise >= 0.10)
    lab, nl = ndimage.label(cand, structure=np.ones((3, 3))); idx = np.arange(1, nl + 1)
    sizes = ndimage.sum(cand, lab, idx); keepids = idx[sizes >= 3]
    # pixel feature layers
    def refl(get, k): return get(k) / 10000.
    br0 = (refl(a, 'B2') + refl(a, 'B3') + refl(a, 'B4')) / 3; br1 = (refl(b, 'B2') + refl(b, 'B3') + refl(b, 'B4')) / 3
    red0 = refl(a, 'B4') / (refl(a, 'B2') + 1e-3); red1 = refl(b, 'B4') / (refl(b, 'B2') + 1e-3)
    nd = lambda x, y: (x - y) / (x + y + 1e-6)
    ndvi0, ndvi1 = nd(refl(a, 'B8'), refl(a, 'B4')), nd(refl(b, 'B8'), refl(b, 'B4'))
    ndbi0, ndbi1 = nd(refl(a, 'B11'), refl(a, 'B8')), nd(refl(b, 'B11'), refl(b, 'B8'))
    bsi = lambda g: nd(refl(g, 'B11') + refl(g, 'B4'), refl(g, 'B8') + refl(g, 'B2')); bsi0, bsi1 = bsi(a), bsi(b)
    vv0, vv1 = (a('VV') - 300) / 10, (b('VV') - 300) / 10; vh0, vh1 = (a('VH') - 300) / 10, (b('VH') - 300) / 10
    if y0 <= 2023: old = s('obp_2022') / 250 >= 0.5
    else: old = (s('ob_v3') > 0) | (s('obp_2023') / 250 >= 0.5)
    old_dens = ndimage.uniform_filter(old.astype('f4'), 21)          # share of old-building px within ~100 m
    dw_dens = ndimage.uniform_filter((base >= 0.3).astype('f4'), 21)  # share of DW-built px within ~100 m at start
    slope = s('slope_x10') / 10
    for k in keepids:
        mk = lab == k; ring = ndimage.binary_dilation(mk, iterations=3) & ~mk & ok
        med = lambda x: float(np.median(x[mk]))
        rr, cc = np.nonzero(mk); x, y = rasterio.transform.xy(tr, rr.mean(), cc.mean()); lo, la = to_ll(x, y)
        mr = [float(np.median(mrise[i][mk])) for i in range(3)]
        d = dict(id='%s-%d%d-%04d' % (CODE[vn], y0 % 100, y1 % 100, k), village=vn, lon=round(lo, 6), lat=round(la, 6), px=int(mk.sum()),
                 fill=float(mk.sum() / ((np.ptp(rr) + 1) * (np.ptp(cc) + 1))),
                 base=med(base), now=med(now), now_max=float(now[mk].max()), rise=med(rise), rise_max=float(rise[mk].max()),
                 mrise_min=min(mr), mrise_n15=sum(m >= 0.15 for m in mr), contrast=med(now) - (float(np.median(now[ring])) if ring.any() else 0),
                 bfreq0=med(P(a('built_freq'))), bfreq1=med(P(b('built_freq'))),
                 trees0=med(P(a('p_trees'))), trees1=med(P(b('p_trees'))), bare0=med(P(a('p_bare'))), bare1=med(P(b('p_bare'))),
                 crops1=med(P(b('p_crops'))), grass1=med(P(b('p_grass'))), shrub1=med(P(b('p_shrub_and_scrub'))),
                 bright0=med(br0), bright1=med(br1), red0=med(red0), red1=med(red1), ndvi0=med(ndvi0), ndvi1=med(ndvi1),
                 ndbi0=med(ndbi0), ndbi1=med(ndbi1), bsi0=med(bsi0), bsi1=med(bsi1), b11_1=med(refl(b, 'B11')), b2_1=med(refl(b, 'B2')),
                 dvv=med(vv1 - vv0), dvh=med(vh1 - vh0), vv1=med(vv1), slope=med(slope), old_frac=float(old[mk].mean()),
                 old_dens=med(old_dens), dw_dens=med(dw_dens), n0=med(a('n_dw')), n1=med(b('n_dw')))
        rows.append(d)
        for geom, val in shapes(mk.astype('u1'), mask=mk, transform=tr):
            feats.append(dict(type='Feature', properties={'id': d['id']}, geometry=mapping(transform(to_ll, shape(geom)))))
    print(vn, 'drift %.3f' % drift, 'candidates', len(keepids), flush=True)
D = pd.DataFrame(rows)
for c in ('bright', 'red', 'ndvi', 'ndbi', 'bsi', 'bfreq', 'trees', 'bare'): D['d_' + c] = D[c + '1'] - D[c + '0']
tag = '%d_%d' % (y0, y1); D.round(4).to_csv(os.path.join(OUT, 'cand_%s.csv' % tag), index=False)
json.dump(dict(type='FeatureCollection', features=feats), open(os.path.join(OUT, 'cand_%s.geojson' % tag), 'w'))
print('total', len(D))
