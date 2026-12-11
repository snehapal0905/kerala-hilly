"""Extract for the Ernakulam-pilot rule on our 5 Wayanad villages.
DW V1 built & trees, MONTHLY MEAN over scenes with < 35% cloud (as in that method), months Jan/Feb/Mar/Nov 2025+2026.
Plus Sentinel-2 Feb 2025 / Feb 2026 RGB composites (Cloud Score+ cs_cdf >= 0.6) for the patch cards.
Same grid as dw_extract.py (10 m, EPSG:32643, village bounds).  -> data/<v>_ekm.tif, data/<v>_s2feb.tif"""
import ee, json, os, sys, requests
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data')
ee.Initialize(project=sys.argv[1])
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))
region = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry'])) for f in vfc['features']]).geometry().bounds()
S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
imgs, names = [], []
for y in (2025, 2026):
    for m in (1, 2, 3, 11):
        s = ee.Date.fromYMD(y, m, 1); e = s.advance(1, 'month')
        ids = S2.filterDate(s, e).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 35)).aggregate_array('system:index')
        dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(s, e).filter(ee.Filter.inList('system:index', ids))
        mean = dw.select(['built', 'trees']).mean().unmask(0).multiply(250).round()
        imgs += [mean.select('built'), mean.select('trees'), dw.select('built').count().unmask(0)]
        names += ['built_%d_%02d' % (y, m), 'trees_%d_%02d' % (y, m), 'n_%d_%02d' % (y, m)]
stack = ee.Image.cat(imgs).rename(names).toUint8()
json.dump(names, open(os.path.join(DATA, 'ekm_bands.json'), 'w'))
rgb = []
for y in (2025, 2026):
    s = ee.Date.fromYMD(y, 2, 1)
    col = S2.filterDate(s, s.advance(1, 'month')).linkCollection(CS, ['cs_cdf']).map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)))
    rgb.append(col.select(['B4', 'B3', 'B2']).median().divide(3000).multiply(255).clamp(0, 255).unmask(0).rename(['r%d' % y, 'g%d' % y, 'b%d' % y]))
rgb = ee.Image.cat(rgb).toUint8()
for f in vfc['features']:
    name = f['properties']['village_name'].replace(' ', '_'); geom = ee.Geometry(f['geometry'])
    for img, suf in ((stack, 'ekm'), (rgb, 's2feb')):
        url = img.clip(geom).getDownloadURL({'region': geom.bounds(), 'scale': 10, 'crs': 'EPSG:32643', 'format': 'GEO_TIFF', 'filePerBand': False})
        r = requests.get(url, timeout=900); r.raise_for_status()
        open(os.path.join(DATA, '%s_%s.tif' % (name, suf)), 'wb').write(r.content); print('saved', name, suf, '%.1f MB' % (len(r.content) / 1e6), flush=True)
