"""Add Test 3 sites (t=3) to the website data.json. Images embedded as base64 (artifact file cap). Veliyankode ids VEL- -> VLK- (clash with Vellanad)."""
import os, io, json, base64, pandas as pd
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
D = [r for r in json.load(open(os.path.join(W, 'data.json'))) if r.get('t', 1) in (1, 2)]
S = 200
for _, r in L.iterrows():
    m = Image.new('RGB', (4 * S + 15, S), 'white')
    for i, t in enumerate(('b', 'a', 's0', 's1')): m.paste(Image.open(os.path.join(O, 'chips', f'{r.id}_{t}.jpg')).resize((S, S), Image.LANCZOS), (i * (S + 5), 0))
    b = io.BytesIO(); m.save(b, 'JPEG', quality=72, optimize=True)
    p = V[r.village]; wid = r.id.replace('VEL-', 'VLK-')
    D.append(dict(id=wid, v=r.village, lon=r.lon, lat=r.lat, px=int(r.px), lab=r.label, lr3=float(r.lr3), rf5=float(round(r.rf5, 3)), r3=int(r.r3), rnd=int(r.in_random), t=3,
                  bd=p['before_date'], ad=p['after_date'], im='data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode(),
                  f=dict(base=round(r.base, 2), rise=round(r.drise, 2), feb=round(r.feb, 2), dtrees=round(r.dtrees, 2), d_bright=round(r.d_bright, 3), d_vv=round(r.d_vv, 2), old_in=round(r.old_in, 2))))
assert len({r['id'] for r in D}) == len(D), 'duplicate ids'
json.dump(D, open(os.path.join(W, 'data.json'), 'w'), separators=(',', ':'))
print(len(D), {t: sum(r.get('t', 1) == t for r in D) for t in (1, 2, 3)}, os.path.getsize(os.path.join(W, 'data.json')) // 1000, 'kB')
