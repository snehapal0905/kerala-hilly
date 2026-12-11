"""
Wayanad new built-up: Stage E-F post-processing (Steps 13-16, 18, 20 of the final methodology).
Inputs: Earth Engine export 04_sites_all.geojson + Deepti's DISTRICT_BOUNDARY.csv,
Census Village Boundary.csv, Pin Code Boundary.csv (optional), Kerala_Districts_Analysis.xlsx.
"""
import csv, json, sys, os, random, math
from collections import Counter
from shapely import wkt
from shapely.geometry import shape, mapping, Point
from shapely.ops import transform
from shapely.strtree import STRtree
from pyproj import Transformer

csv.field_size_limit(10**9)
DL = os.path.expanduser('~/Downloads')
OUT = os.path.join(DL, 'wayanad_final', 'outputs')
os.makedirs(OUT, exist_ok=True)
P = 'WAYANAD_production_'

# Methodology thresholds (Deepti's "Final Methodology (No Model)", starting values)
ROAD_RATIO, ROAD_WIDTH, LARGE_M2 = 4, 15, 10000
TIER_A, TIER_B, TIER_C = 4, 3, 2
SAMPLE_PER_TIER = 200

to_utm = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
swap = lambda x, y, z=None: (y, x)

# ---------- Deepti's district boundary ----------
dist = None
with open(os.path.join(DL, 'DISTRICT_BOUNDARY.csv'), encoding='utf-8-sig') as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if row[2].strip().lower() == 'wayanad' and row[3].strip().lower() == 'kerala':
            dist = wkt.loads(row[1]); break
assert dist is not None, 'Wayanad not found in DISTRICT_BOUNDARY.csv'
if dist.centroid.x < 30: dist = transform(swap, dist)
dist = dist.buffer(0)
print('District (Deepti) area km2: %.1f' % (transform(to_utm, dist).area / 1e6))

# ---------- Deepti's villages ----------
villages = []
with open(os.path.join(DL, 'Census Village Boundary.csv'), encoding='utf-8-sig') as fh:
    r = csv.DictReader(fh)
    for row in r:
        if row['STATE_NAME'].upper() != 'KERALA' or row['DISTRICT_NAME'].strip().lower() != 'wayanad':
            continue
        g = wkt.loads(row['WKT'])
        if g.centroid.x < 30: g = transform(swap, g)     # file stores lat lon -> lon lat
        villages.append({'village_code': row['VILLAGE_CODE'], 'village_name': row['VILLAGE_NAME'],
                         'sub_district': row['SUB_DISTRICT_NAME'], 'geom': g.buffer(0)})
print('Villages in Wayanad (Deepti):', len(villages))

# ---------- Deepti's pincodes (optional) ----------
pins = []
pin_path = os.path.join(DL, 'deepti_dl', 'pincode.csv')
if os.path.exists(pin_path) and os.path.getsize(pin_path) > 1e6:
    with open(pin_path, encoding='utf-8-sig') as fh:
        r = csv.reader(fh); h = next(r)
        hl = [c.lower() for c in h]
        gi = hl.index('wkt') if 'wkt' in hl else next(i for i, c in enumerate(hl) if c in ('the_geom', 'geometry'))
        pi = next((i for i, c in enumerate(hl) if 'pin' in c), None)
        mb = dist.bounds
        for row in r:
            if len(row) <= gi or not row[gi][:5].upper().startswith(('MULTI', 'POLYG')): continue
            try: g = wkt.loads(row[gi])
            except Exception: continue
            if g.centroid.x < 30: g = transform(swap, g)
            b = g.bounds
            if b[2] < mb[0] or b[0] > mb[2] or b[3] < mb[1] or b[1] > mb[3]: continue
            if g.intersects(dist):
                pins.append({'pincode': row[pi] if pi is not None else '', 'geom': g.buffer(0)})
    print('Pincodes touching Wayanad (Deepti):', len(pins), '| pincode column:', h[pi] if pi is not None else None)
else:
    print('Pincode file not available yet; pincode column left blank')

vtree = STRtree([v['geom'] for v in villages])
ptree = STRtree([p['geom'] for p in pins]) if pins else None
def lookup(pt):
    v = vtree.query(pt, predicate='within')
    vv = villages[v[0]] if len(v) else None
    pc = ''
    if ptree is not None:
        q = ptree.query(pt, predicate='within')
        if len(q): pc = pins[q[0]]['pincode']
    return vv, pc

# ---------- Earth Engine sites (04) ----------
d = json.load(open(os.path.join(DL, P + '04_sites_all.geojson'), encoding='utf-8'))
sites = []
for f in d['features']:
    p = dict(f['properties']); g = shape(f['geometry'])
    gu = transform(to_utm, g)
    mrr = gu.minimum_rotated_rectangle
    xs = list(mrr.exterior.coords)
    e1 = math.dist(xs[0], xs[1]); e2 = math.dist(xs[1], xs[2])
    L, W = max(e1, e2), max(min(e1, e2), 1)
    pt = Point(p['lon'], p['lat'])
    p['ee_status'] = p['status']; p['ee_tier'] = p['tier']
    p['length_m'] = round(L, 1); p['width_m'] = round(W, 1)
    p['inside_deepti_district'] = int(dist.contains(pt))
    is_road = (L / W > ROAD_RATIO) and (W < ROAD_WIDTH)
    persists = p['vv_pass'] == 1 and p['ndvi_recovered'] == 0 and p['dw_pass'] == 1
    if not p['inside_deepti_district']: st = 'outside_district'
    elif is_road: st = 'dropped_road'
    elif not persists: st = 'rejected_not_persistent'
    elif p['area_m2'] > LARGE_M2: st = 'review_large'
    else: st = 'kept'
    vm = p['votes_median']
    p['tier'] = 'A' if vm >= TIER_A else ('B' if vm >= TIER_B else 'C')
    p['status'] = st
    sites.append((p, g))

print('Status (methodology rules):', Counter(p['status'] for p, _ in sites))
print('Kept by tier:', Counter(p['tier'] for p, _ in sites if p['status'] == 'kept'))

# attach village + pincode to every site
for p, g in sites:
    v, pc = lookup(Point(p['lon'], p['lat']))
    p['village_code'] = v['village_code'] if v else ''
    p['village_name'] = v['village_name'] if v else ''
    p['sub_district'] = v['sub_district'] if v else ''
    p['pincode'] = pc

FIELDS = ['site_id', 'village_name', 'village_code', 'sub_district', 'pincode', 'lon', 'lat', 'area_m2',
          'pixels', 'votes_median', 'votes_mean', 'agree_share', 'zVV', 'change_month', 'recent',
          'months_persisted', 'vv_pass', 'ndvi_recovered', 'dw_pass', 'length_m', 'width_m',
          'status', 'tier', 'score', 'ee_status', 'ee_tier', 'map_link']
sites.sort(key=lambda s: (-(s[0]['score'] or 0)))
for i, (p, _) in enumerate(sites): p['site_id'] = 'WYD-%05d' % (i + 1)

def write_csv(name, rows, fields):
    with open(os.path.join(OUT, name), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore'); w.writeheader()
        for r_ in rows: w.writerow(r_)

def write_geojson(name, feats):
    json.dump({'type': 'FeatureCollection', 'features': feats},
              open(os.path.join(OUT, name), 'w', encoding='utf-8'))

# 05 all sites table
write_csv(P + '05_sites_all_table.csv', [p for p, _ in sites], FIELDS)

kept = [(p, g) for p, g in sites if p['status'] == 'kept']
keptAB = [(p, g) for p, g in kept if p['tier'] in ('A', 'B')]
# 06 human check (Step 16)
CHECK = FIELDS + ['wayback_before_date', 'wayback_after_date', 'confirmed', 'checked_by', 'note']
write_csv(P + '06_tierAB_human_check.csv', [p for p, _ in keptAB], CHECK)
# kept sites map layer (Tier A/B/C) + large-block review list
write_geojson(P + '04b_kept_sites.geojson',
              [{'type': 'Feature', 'geometry': mapping(g), 'properties': {k: p.get(k) for k in FIELDS}} for p, g in kept])
write_csv(P + '06b_large_blocks_review.csv', [p for p, _ in sites if p['status'] == 'review_large'], FIELDS + ['confirmed', 'note'])

# 07 precision sample (Step 18)
rnd = random.Random(42); sample = []
for t in 'ABC':
    pool = [p for p, _ in kept if p['tier'] == t]; rnd.shuffle(pool); sample += pool[:SAMPLE_PER_TIER]
write_csv(P + '07_precision_sample_200_per_tier.csv', sample, FIELDS + ['really_new'])

# 08 recall sample: 100 random 500 m cells inside Deepti's district
rnd = random.Random(7); cells = []
dist_u = transform(to_utm, dist); minx, miny, maxx, maxy = dist_u.bounds
to_ll = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True).transform
abu = [(transform(to_utm, Point(p['lon'], p['lat']))) for p, _ in keptAB]
while len(cells) < 100:
    x, y = rnd.uniform(minx, maxx), rnd.uniform(miny, maxy)
    if not dist_u.contains(Point(x, y)): continue
    lon, lat = to_ll(x, y)
    n = sum(1 for q in abu if abs(q.x - x) <= 250 and abs(q.y - y) <= 250)
    v, pc = lookup(Point(lon, lat))
    cells.append({'cell_id': 'R%03d' % (len(cells) + 1), 'lon': round(lon, 6), 'lat': round(lat, 6),
                  'village_name': v['village_name'] if v else '', 'detected_sites': n,
                  'map_link': 'https://www.google.com/maps/@%.6f,%.6f,250m/data=!3m1!1e3' % (lat, lon),
                  'new_buildings_seen': ''})
write_csv(P + '08_recall_sample_cells.csv', cells, list(cells[0].keys()))

# ---------- Step 20: village ranking ----------
# Terrain: Deepti's Kerala_Districts_Analysis.xlsx -> Wayanad = Hilly (~85%), so one terrain group.
for v in villages:
    vg = v['geom']; in_v = [p for p, g in keptAB if vg.contains(Point(p['lon'], p['lat']))]
    v['terrain'] = 'hilly'
    v['n_sites'] = len(in_v)
    v['new_ha'] = round(sum(p['area_m2'] for p in in_v) / 1e4, 4)
    v['n_recent'] = sum(1 for p in in_v if p['recent'] == 1)
    v['recency'] = round(v['n_recent'] / max(len(in_v), 1), 4)
    v['n_tierA'] = sum(1 for p in in_v if p['tier'] == 'A')
    v['n_tierB'] = sum(1 for p in in_v if p['tier'] == 'B')
    v['area_km2'] = round(transform(to_utm, vg).area / 1e6, 3)
    v['pincode'] = lookup(vg.representative_point())[1]
    c = vg.representative_point(); v['lon'], v['lat'] = round(c.x, 6), round(c.y, 6)

def pct(key, out):
    vals = sorted(v[key] for v in villages); n = len(vals)
    for v in villages:   # percentile rank, ties share the same value
        below = sum(1 for x in vals if x < v[key]); eq = sum(1 for x in vals if x == v[key])
        v[out] = round(100 * (below + 0.5 * (eq - 1)) / max(n - 1, 1), 2)
pct('new_ha', 'pct_new_ha'); pct('n_sites', 'pct_sites'); pct('recency', 'pct_recency')
for v in villages: v['rank_score'] = round((v['pct_new_ha'] + v['pct_sites'] + v['pct_recency']) / 3, 2)
pct('rank_score', 'final_percentile')
villages.sort(key=lambda v: (-v['rank_score'], -v['new_ha']))
for i, v in enumerate(villages): v['rank'] = i + 1
VF = ['rank', 'village_name', 'village_code', 'sub_district', 'pincode', 'terrain', 'area_km2', 'n_sites',
      'n_tierA', 'n_tierB', 'new_ha', 'n_recent', 'recency', 'pct_new_ha', 'pct_sites', 'pct_recency',
      'rank_score', 'final_percentile', 'lon', 'lat']
write_csv('WAYANAD_villages_ranked.csv', villages, VF)
write_geojson('WAYANAD_villages_ranked.geojson',
              [{'type': 'Feature', 'geometry': mapping(v['geom']), 'properties': {k: v[k] for k in VF}} for v in villages])

summary = {
    'district_area_km2_deepti': round(dist_u.area / 1e6, 1),
    'villages': len(villages), 'pincodes': len(pins),
    'sites_from_earth_engine': len(sites),
    'status_counts': dict(Counter(p['status'] for p, _ in sites)),
    'kept_by_tier': dict(Counter(p['tier'] for p, _ in kept)),
    'tierAB_sites': len(keptAB),
    'villages_with_sites': sum(1 for v in villages if v['n_sites'] > 0),
}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=2)
print(json.dumps(summary, indent=2))
