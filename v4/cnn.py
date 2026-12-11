"""Small CNN (and CNN + tabular hybrid) on 16x16 x 37-channel windows. LOVO over 15 villages + hill test. -> res_cnn.csv, oof/hill preds"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from compare import metr
from sklearn.metrics import average_precision_score
torch.set_num_threads(8)
A = pd.read_csv('all.csv', low_memory=False)
Z = {}
for s in ('v3', 'v3b', 'v3c', 'hill'):
    d = np.load(f'cnn_{s}.npz'); Z.update({f'{s}:{i}': x for i, x in zip(d['ids'], d['X'])})
L = A[A.y.notna() & (A.test != 'HILL')].reset_index(drop=True); HL = A[A.y.notna() & (A.test == 'HILL')].reset_index(drop=True)
TAB = ['d_bright', 'feb', 'base', 'old_in', 'd_vv']
XL = np.stack([Z[u] for u in L.uid]).astype(np.float32); XH = np.stack([Z[u] for u in HL.uid]).astype(np.float32)
TL = L[TAB].values.astype(np.float32); TH = HL[TAB].values.astype(np.float32)
y = L.y.values.astype(np.float32); yh = HL.y.values.astype(int)
class Net(nn.Module):
    def __init__(s, ntab):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(37, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.t = ntab; s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(64 + ntab, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, t): z = s.f(x); return s.h(torch.cat([z, t], 1) if s.t else z).squeeze(1)
def prep(Xtr, Xte, Ttr, Tte):
    mu = np.nanmean(Xtr, (0, 2, 3), keepdims=True); sd = np.nanstd(Xtr, (0, 2, 3), keepdims=True) + 1e-6
    f = lambda X: np.nan_to_num((X - mu) / sd).astype(np.float32)
    tm = np.nanmedian(Ttr, 0); Ttr = np.where(np.isnan(Ttr), tm, Ttr); Tte = np.where(np.isnan(Tte), tm, Tte)
    tmu, tsd = Ttr.mean(0), Ttr.std(0) + 1e-6
    return f(Xtr), f(Xte), ((Ttr - tmu) / tsd).astype(np.float32), ((Tte - tmu) / tsd).astype(np.float32)
def fit_pred(Xtr, ytr, Xte, Ttr, Tte, tab, seed, ep=30):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, Xte, Ttr, Tte = prep(Xtr, Xte, Ttr, Tte); n = Ttr.shape[1] if tab else 0
    m = Net(n); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ytr.mean()) / ytr.mean()))
    Xt, yt, Tt = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Ttr)
    for e in range(ep):
        m.train(); idx = torch.randperm(len(Xt))
        for b in range(0, len(idx), 64):
            j = idx[b:b + 64]; xb = Xt[j]
            if np.random.rand() < .5: xb = xb.flip(3)
            if np.random.rand() < .5: xb = xb.flip(2)
            xb = torch.rot90(xb, np.random.randint(4), (2, 3))
            opt.zero_grad(); l = lossf(m(xb, Tt[j]), yt[j]); l.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        xe = torch.tensor(Xte); te = torch.tensor(Tte)
        return np.mean([torch.sigmoid(m(torch.rot90(xe, k, (2, 3)), te)).numpy() for k in range(4)], 0)  # test-time aug
rows, O, OH = [], {}, {}
V = L.village.values
for name, tab in (('CNN (S2+S1+DW windows)', False), ('Hybrid CNN + RF5 features', True)):
    p = np.zeros(len(L))
    for v in sorted(set(V)):
        tr, te = V != v, V == v
        p[te] = np.mean([fit_pred(XL[tr], y[tr], XL[te], TL[tr], TL[te], tab, s) for s in range(1)], 0)
        print(name, v, flush=True)
    ph = np.mean([fit_pred(XL, y, XH, TL, TH, tab, s) for s in range(1)], 0)
    O[name] = p; OH[name] = ph
    rnd = (L.in_random == 1).values
    r = dict(features='37-ch image windows' + (' + RF5' if tab else ''), model=name, nfeat=37 * 256 + (5 if tab else 0), **metr(p, y.astype(int)))
    r['AP_random'] = average_precision_score(y[rnd], p[rnd]); r.update({'H_' + k: v for k, v in metr(ph, yh).items()}); rows.append(r)
R = pd.DataFrame(rows).round(3); R.to_csv('res_cnn.csv', index=False); print(R.to_string(index=False))
pd.DataFrame(O).assign(uid=L.uid).to_parquet('oof_cnn.parquet'); pd.DataFrame(OH).assign(uid=HL.uid).to_parquet('hill_cnn.parquet')
