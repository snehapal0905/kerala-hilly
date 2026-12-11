"""
Per-month Dynamic World medians for month options 2 and 3.
For each pilot village: built/crops/trees median and clear-obs count for Jan, Feb, Mar, Nov of 2025 and 2026.
Same grid as dw_extract.py. Values stored as uint8 (prob x 250).
Usage: python dw_monthly_extract.py <EE_PROJECT_ID>  -> data/<village>_monthly.tif, data/monthly_bands.json
"""
import ee, json, os, sys, requests

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data')
ee.Initialize(project=sys.argv[1])
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))
region = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry'])) for f in vfc['features']]).geometry().bounds()
cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
MONTHS, YEARS, CLS = [1, 2, 3, 11], [2025, 2026], ['built', 'crops', 'trees']

imgs, names = [], []
for y in YEARS:
    for m in MONTHS:
        s = ee.Date.fromYMD(y, m, 1)
        col = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(s, s.advance(1, 'month')) \
            .linkCollection(cs, ['cs_cdf']).map(lambda im: im.select(CLS).updateMask(im.select('cs_cdf').gte(0.6)))
        med = col.median().unmask(0).multiply(250).round()
        n = col.select('built').count().unmask(0)
        imgs += [med.select(c) for c in CLS] + [n]
        names += ['%s_%d_%02d' % (c, y, m) for c in CLS] + ['n_%d_%02d' % (y, m)]
stack = ee.Image.cat(imgs).rename(names).toUint8()
json.dump(names, open(os.path.join(DATA, 'monthly_bands.json'), 'w'))
for f in vfc['features']:
    name = f['properties']['village_name'].replace(' ', '_'); geom = ee.Geometry(f['geometry'])
    url = stack.clip(geom).getDownloadURL({'region': geom.bounds(), 'scale': 10, 'crs': 'EPSG:32643',
                                           'format': 'GEO_TIFF', 'filePerBand': False})
    r = requests.get(url, timeout=900); r.raise_for_status()
    out = os.path.join(DATA, '%s_monthly.tif' % name); open(out, 'wb').write(r.content)
    print('saved', out, '%.1f MB' % (len(r.content) / 1e6), flush=True)
