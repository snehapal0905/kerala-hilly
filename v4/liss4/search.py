"""Search Bhoonidhi for LISS-IV scenes over Puthoor (Kannur). Only lists scenes, downloads nothing.
Before window: Nov 2024 - Mar 2025. After window: Nov 2025 - May 2026. -> scenes.csv"""
import json, os, requests, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); TK = os.path.join(H, 'token.json')
t = json.load(open(TK)); API = 'https://bhoonidhi-api.nrsc.gov.in'
def refresh():
    r = requests.post(API + '/auth/token', json={'userId': t['userId'], 'refresh_token': t['refresh_token'], 'grant_type': 'refresh_token'}, timeout=60)
    if r.ok: t.update(r.json()); json.dump(t, open(TK, 'w'))
    return r.ok
BBOX = [75.579, 11.7541, 75.6633, 11.8382]   # Puthoor
rows = []
for coll in ['ResourceSat-2_LISS4-MX70_L2', 'ResourceSat-2A_LISS4-MX70_L2']:
    for win in ['2024-11-01T00:00:00Z/2025-03-31T23:59:59Z', '2025-11-01T00:00:00Z/2026-05-31T23:59:59Z']:
        body = {'collections': [coll], 'bbox': BBOX, 'datetime': win, 'limit': 200}
        for attempt in range(2):
            r = requests.post(API + '/data/search', json=body, headers={'Authorization': 'Bearer ' + t['access_token']}, timeout=120)
            if r.status_code == 401 and attempt == 0 and refresh(): continue
            break
        print(coll, win[:10], r.status_code)
        if not r.ok: print(r.text[:300]); continue
        for f in r.json().get('features', []):
            p = f.get('properties', {})
            rows.append(dict(id=f.get('id'), collection=coll, datetime=p.get('datetime'), cloud=p.get('eo:cloud_cover', p.get('CloudCover')),
                             online=p.get('Online'), props=json.dumps(p)[:400]))
D = pd.DataFrame(rows); D.to_csv(os.path.join(H, 'scenes.csv'), index=False)
pd.set_option('display.width', 200); print(D.drop(columns='props').to_string() if len(D) else 'no scenes')
