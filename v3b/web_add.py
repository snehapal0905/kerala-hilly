import os, json, numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs'); W = 'C:/Users/Sneha/OneDrive/Desktop/change_check_2526'
L0 = pd.read_csv(os.path.join(H, '..', 'v3', 'outputs', 'labels.csv')); L0 = L0[L0.label != 'UNSURE']
f = ['d_bright', 'feb', 'dtrees']
lr = make_pipeline(StandardScaler(), LogisticRegression(penalty='l1', C=0.5, solver='liblinear', class_weight='balanced')).fit(L0[f].fillna(0), L0.label.isin(['NEW', 'CLEARED']))
L = pd.read_csv(os.path.join(O, 'labels.csv')); L['lr3'] = lr.predict_proba(L[f].fillna(0))[:, 1].round(3)
V = {x['properties']['name']: x['properties'] for x in json.load(open(os.path.join(H, 'data', 'villages.geojson')))['features']}
D = json.load(open(os.path.join(W, 'data.json')))
for r in D: r.setdefault('t', 1)
D = [r for r in D if r['t'] == 1]
for _, r in L.iterrows():
    out = os.path.join(W, 'img', f'{r.id}.jpg')
    m = Image.new('RGB', (4 * 240 + 15, 240), 'white')
    for i, t in enumerate(('b', 'a', 's0', 's1')): m.paste(Image.open(os.path.join(O, 'chips', f'{r.id}_{t}.jpg')).resize((240, 240), Image.LANCZOS), (i * 245, 0))
    m.save(out, quality=78)
    p = V[r.village]
    D.append(dict(id=r.id, v=r.village, lon=r.lon, lat=r.lat, px=int(r.px), lab=r.label, lr3=float(r.lr3), rf5=float(round(r.rf5, 3)), r3=int(r.r3), rnd=int(r.in_random), t=2,
                  bd=p['before_date'], ad=p['after_date'], f=dict(base=round(r.base, 2), rise=round(r.drise, 2), feb=round(r.feb, 2), dtrees=round(r.dtrees, 2), d_bright=round(r.d_bright, 3), d_vv=round(r.d_vv, 2), old_in=round(r.old_in, 2))))
json.dump(D, open(os.path.join(W, 'data.json'), 'w'))
print(len(D), sum(r['t'] == 2 for r in D))
print(' '.join(sorted(L.id)))
