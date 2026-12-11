"""Cut 16x16 px (160 m) windows around each candidate -> cnn_<set>.npz (X: n x 37 x 16 x 16, ids).
Channels: DW built x5 months P0, x5 P1, trees x5 P0, x5 P1, S2 B2 B3 B4 B8 B11 B12 P0, P1, S1 VV VH P0, P1, patch mask."""
import sys, json, warnings, numpy as np, rasterio, pandas as pd
warnings.filterwarnings('ignore')
from rasterio import features as rf
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
s, o, d = sys.argv[1:4]
BN = json.load(open(f'{d}/bands.json')); G = json.load(open(f'{o}/cands.geojson'))['features']
C = pd.read_csv(f'{o}/cands.csv').set_index('id')
to = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
M = ['11', '12', '01', '02', '03']; W = 16; H = W // 2
def stack(v):
    A = {k: rasterio.open(f'{d}/{v}_{k}.tif') for k in ('P0', 'P1')}; R = {k: A[k].read().astype(np.float32) for k in A}
    g = lambda k, b: R[k][BN[k].index(b)]
    ch = []
    for t in ('b_', 't_'):
        for p in ('P0', 'P1'):
            for m in M: a = g(p, t + m); ch.append(np.where(a == 255, np.nan, a / 250))
    for p in ('P0', 'P1'):
        for b in ('B2', 'B3', 'B4', 'B8', 'B11', 'B12'): ch.append(g(p, b) / 1e4)
    for p in ('P0', 'P1'):
        for b in ('VV', 'VH'): ch.append((g(p, b) - 300) / 10)
    X = np.pad(np.stack(ch), ((0, 0), (H, H), (H, H)), constant_values=np.nan)
    return X, A['P0'].transform
X, ids, cache = [], [], {}
for f in G:
    i = f['properties']['id']; v = C.loc[i, 'village']
    if v not in cache: cache = {v: stack(v)}
    S, tr = cache[v]; g = transform(to, shape(f['geometry']))
    r, c = rasterio.transform.rowcol(tr, g.centroid.x, g.centroid.y)
    win = S[:, r:r + W, c:c + W]  # padded by H, so this is centred
    wt = tr * rasterio.Affine.translation(c - H, r - H)
    mask = rf.rasterize([g], (W, W), transform=wt).astype(np.float32)[None]
    X.append(np.concatenate([win, mask])); ids.append(i)
X = np.stack(X); np.savez_compressed(f'cnn_{s}.npz', X=X, ids=np.array(ids)); print(s, X.shape, np.isnan(X).mean().round(3))
