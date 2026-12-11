"""Step 18 precision: visual check of every kept site on Esri Wayback (2024-11-18 vs 2026-11-18)."""
import csv, math, json, os
from collections import Counter, defaultdict
OUT = os.path.expanduser('~/Downloads/wayanad_final/outputs')
# label: new_building | land_cleared | unclear | not_building ; reason for false positives
L = {
 'WYD-00006': ('not_building', 'tree canopy, no change'),
 'WYD-00026': ('not_building', 'coconut plantation, no change'),
 'WYD-00063': ('land_cleared', 'ground cleared around an existing building, no new roof'),
 'WYD-00066': ('land_cleared', 'bare plot cleared beside road, possible construction start'),
 'WYD-00077': ('land_cleared', 'small bare patch under trees, possible construction start'),
 'WYD-00111': ('unclear', 'small change near existing houses, not clear'),
 'WYD-00129': ('not_building', 'trees, no change'),
 'WYD-00395': ('not_building', 'grass plot, no change'),
 'WYD-00438': ('new_building', 'new orange-roof building next to existing large building'),
 'WYD-00626': ('not_building', 'road / trees, no new building'),
 'WYD-00627': ('not_building', 'trees, clearing is outside the site'),
 'WYD-01146': ('not_building', 'existing building, present in both images'),
 'WYD-01691': ('not_building', 'existing houses, present in both images'),
 'WYD-03570': ('not_building', 'road edge / field, no change'),
 'WYD-03637': ('not_building', 'existing building, present in both images'),
 'WYD-08114': ('land_cleared', 'plot cleared next to a newly built house'),
 'WYD-11924': ('unclear', 'possible new white roof at roadside, not clear'),
 'WYD-13858': ('not_building', 'trees, no change'),
 'WYD-18160': ('not_building', 'existing houses, no clear change'),
 'WYD-24822': ('new_building', 'new building on plot that was bare in 2024'),
 'WYD-26854': ('not_building', 'trees, no change'),
 'WYD-27998': ('new_building', 'new building on plot that was bare soil in 2024'),
}
CAUSE = {'tree canopy': 'vegetation', 'trees': 'vegetation', 'grass': 'vegetation', 'coconut': 'coconut / plantation',
         'existing': 'existing building (not masked)', 'road': 'road'}
def cause(note):
    for k, v in CAUSE.items():
        if note.startswith(k): return v
    return 'other'
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (round(100*(c-h)/d, 1), round(100*(c+h)/d, 1))
rows = [r for r in csv.DictReader(open(os.path.join(OUT, 'WAYANAD_production_05_sites_all_table.csv'), encoding='utf-8')) if r['status'] == 'kept']
out = []
for r in rows:
    lab, note = L[r['site_id']]
    out.append({'site_id': r['site_id'], 'tier': r['tier'], 'village_name': r['village_name'], 'pincode': r['pincode'],
                'lat': r['lat'], 'lon': r['lon'], 'area_m2': round(float(r['area_m2'])), 'change_month': r['change_month'],
                'visual_label': lab, 'true_positive_strict': int(lab == 'new_building'),
                'true_positive_incl_construction': int(lab in ('new_building', 'land_cleared')),
                'false_positive': int(lab == 'not_building'),
                'false_positive_cause': cause(note) if lab == 'not_building' else '', 'note': note,
                'checked_by': 'Claude (visual pre-check, needs human confirmation)', 'map_link': r['map_link']})
with open(os.path.join(OUT, 'WAYANAD_accuracy_site_labels.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
summ = []
for grp in ['A', 'B', 'C', 'A+B', 'All']:
    s = [o for o in out if grp == 'All' or o['tier'] in grp.split('+')]
    n = len(s); c = Counter(o['visual_label'] for o in s)
    tp, tpc, fp, un = c['new_building'], c['new_building'] + c['land_cleared'], c['not_building'], c['unclear']
    lo, hi = wilson(tp, n); lo2, hi2 = wilson(tpc, n)
    summ.append({'tier': grp, 'sites': n, 'new_building': tp, 'land_cleared': c['land_cleared'], 'unclear': un,
                 'false_positive': fp,
                 'precision_strict_pct': round(100*tp/n, 1) if n else '', 'precision_strict_95CI': '%s-%s' % (lo, hi),
                 'precision_incl_construction_pct': round(100*tpc/n, 1) if n else '', 'precision_incl_construction_95CI': '%s-%s' % (lo2, hi2),
                 'false_positive_rate_pct': round(100*fp/n, 1) if n else ''})
with open(os.path.join(OUT, 'WAYANAD_accuracy_summary.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
fpc = Counter(o['false_positive_cause'] for o in out if o['false_positive'])
with open(os.path.join(OUT, 'WAYANAD_false_positive_causes.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(['cause', 'sites', 'share_of_false_positives_pct'])
    for k, v in fpc.most_common(): w.writerow([k, v, round(100*v/sum(fpc.values()), 1)])
for s in summ: print(s)
print(dict(fpc))
