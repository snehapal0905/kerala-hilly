import os, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs'); W = os.path.join(O, 'web'); os.makedirs(os.path.join(W, 'img'), exist_ok=True)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
L = pd.read_csv(os.path.join(O, 'labels.csv')); L['y'] = L.label.isin(['NEW', 'CLEARED']).astype(int)
V = {f['properties']['name']: f['properties'] for f in json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']}
f = ['d_bright', 'feb', 'dtrees']; D = L[L.label != 'UNSURE']; o = pd.Series(np.nan, index=L.index)
for v in L.village.unique():
    tr = D[D.village != v]; m = make_pipeline(StandardScaler(), LogisticRegression(penalty='l1', C=0.5, solver='liblinear', class_weight='balanced')).fit(tr[f].fillna(0), tr.y)
    te = L.village == v; o[te] = m.predict_proba(L.loc[te, f].fillna(0))[:, 1]
L['lr3'] = o.round(3); L = L.merge(pd.read_csv(os.path.join(O, 'oof.csv')).rename(columns={'oof_score': 'rf5'}), on='id', how='left')
# RF5 oof for unsure rows: use full-fit score
S = pd.read_csv(os.path.join(O, 'scores.csv')).set_index('id').score; L['rf5'] = L.rf5.fillna(L.id.map(S))
r3 = (L.base < .30) & (L.drise >= .15) & (L.feb >= .15) & (L.jfm_n >= 2) & (L.dtrees < 0) & (L.px >= 4); L['r3'] = r3.astype(int)
L.to_csv(os.path.join(O, 'labels_scored.csv'), index=False)
rows = []
for _, r in L.iterrows():
    out = os.path.join(W, 'img', f'{r.id}.jpg')
    if not os.path.exists(out):
        m = Image.new('RGB', (4 * 240 + 15, 240), 'white')
        for i, t in enumerate(('b', 'a', 's0', 's1')): m.paste(Image.open(os.path.join(O, 'chips', f'{r.id}_{t}.jpg')).resize((240, 240), Image.LANCZOS), (i * 245, 0))
        m.save(out, quality=78)
    p = V[r.village]
    rows.append(dict(id=r.id, v=r.village, lon=r.lon, lat=r.lat, px=int(r.px), lab=r.label, lr3=r.lr3, rf5=round(r.rf5, 3), r3=int(r.r3), rnd=int(r.in_random),
                     bd=p['before_date'], ad=p['after_date'], f=dict(base=round(r.base, 2), rise=round(r.drise, 2), feb=round(r.feb, 2), dtrees=round(r.dtrees, 2), d_bright=round(r.d_bright, 3), d_vv=round(r.d_vv, 2), old_in=round(r.old_in, 2))))
json.dump(rows, open(os.path.join(W, 'data.json'), 'w'))
print(len(rows), L[['lr3', 'rf5']].describe().round(2))
