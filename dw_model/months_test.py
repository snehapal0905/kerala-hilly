"""
Month-window test for the question "should we take Nov?".
Same 5 pilot villages, same Cloud Score+ mask (0.6), same 0.3 rule; only the months change.
Usage: python months_test.py <EE_PROJECT_ID>   -> outputs/months_test.csv
"""
import ee, json, os, sys, csv

HERE = os.path.dirname(os.path.abspath(__file__))
ee.Initialize(project=sys.argv[1])
vfc = json.load(open(os.path.join(HERE, 'data', 'pilot_villages.geojson')))
villages = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), f['properties']) for f in vfc['features']])
geom = villages.geometry()
cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
CLS = ['crops', 'trees', 'built']

def comp(start, end, months=None):
    col = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(geom).filterDate(start, end) \
        .linkCollection(cs, ['cs_cdf'])
    if months:
        col = col.filter(ee.Filter.calendarRange(months[0], months[0], 'month')) if len(months) == 1 else \
            col.filter(ee.Filter.Or(*[ee.Filter.calendarRange(m, m, 'month') for m in months]))
    col = col.map(lambda im: im.select(CLS).updateMask(im.select('cs_cdf').gte(0.6)))
    return col.median(), col.select('built').count().unmask(0)

water = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0)
ob23 = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(geom) \
    .filterDate('2023-01-01', '2024-01-01').select('building_presence').mosaic().unmask(0)

SETUPS = {
    'A_Nov_only':      (('2025-11-01', '2025-12-01', None), ('2026-11-01', '2026-12-01', None)),
    'B_Nov_Dec_Jan':   (('2024-11-01', '2025-02-01', None), ('2025-11-01', '2026-02-01', None)),
    'C_JanMar_plus_Nov': (('2025-01-01', '2026-01-01', [1, 2, 3, 11]), ('2026-01-01', '2026-12-01', [1, 2, 3, 11])),
}
rows = []
for name, (w1, w2) in SETUPS.items():
    m1, n1 = comp(*w1); m2, n2 = comp(*w2)
    b1, b2 = m1.select('built').unmask(0), m2.select('built').unmask(0)
    c1, c2 = m1.select('crops').unmask(0), m2.select('crops').unmask(0)
    valid = n1.gte(2).And(n2.gte(2)).And(water.lt(50))
    new = valid.And(b1.lt(0.3)).And(b2.gte(0.3)).And(c2.lt(c1))
    strict = valid.And(b1.lt(0.1)).And(b2.gte(0.35))
    img = ee.Image.cat([
        ee.Image(1).rename('all'), n1.rename('n1'), n2.rename('n2'), valid.Not().rename('nodata'),
        new.rename('new'), new.And(b1.gte(0.2)).rename('new_flicker'),
        new.And(ob23.gte(0.5)).rename('new_old_bldg'), strict.rename('strict'),
        b2.subtract(b1).abs().updateMask(valid.And(ob23.gte(0.5))).rename('abs_d_built_oldbldg'),
    ])
    s = img.select(['all', 'nodata', 'new', 'new_flicker', 'new_old_bldg', 'strict']) \
        .reduceRegion(ee.Reducer.sum(), geom, 10, maxPixels=1e10).getInfo()
    med = img.select(['n1', 'n2', 'abs_d_built_oldbldg']) \
        .reduceRegion(ee.Reducer.median(), geom, 10, maxPixels=1e10).getInfo()
    r = {'setup': name, 'window_2025': '%s..%s %s' % w1, 'window_2026': '%s..%s %s' % w2,
         'median_clear_obs_2025': med['n1'], 'median_clear_obs_2026': med['n2'],
         'nodata_pct': round(100 * s['nodata'] / s['all'], 1),
         'new_px': round(s['new']), 'new_ha': round(s['new'] * 0.01, 1),
         'new_flicker_pct': round(100 * s['new_flicker'] / max(s['new'], 1), 1),
         'new_on_2023_building_pct': round(100 * s['new_old_bldg'] / max(s['new'], 1), 1),
         'strict_new_px': round(s['strict']),
         'median_abs_built_change_on_old_buildings': round(med['abs_d_built_oldbldg'] or 0, 3)}
    print(r, flush=True); rows.append(r)
with open(os.path.join(HERE, 'outputs', 'months_test.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
