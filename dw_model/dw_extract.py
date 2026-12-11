"""
Steps 1-2 (Earth Engine): clear months + Dynamic World yearly composites for the 5 pilot villages.
Usage:  python dw_extract.py <EE_PROJECT_ID>
Output: data/months_check.csv, data/<village>_stack.tif (one GeoTIFF per village, 10 m, EPSG:32643)
"""
import ee, json, os, sys, csv, requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
ee.Initialize(project=sys.argv[1])

YEARS = {'2025': ('2025-01-01', '2026-01-01'), '2026': ('2026-01-01', '2026-12-01')}
CS_MIN = 0.60          # Cloud Score+ cs_cdf: pixel is "clear" at >= 0.6 (Google's recommended value)
MIN_CLEAR = 2          # a month is usable if the median pixel has >= 2 clear DW observations in BOTH years
CLASSES = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops', 'shrub_and_scrub', 'built', 'bare']

vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))
villages = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), f['properties']) for f in vfc['features']])
region = villages.geometry().bounds()

cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)

def dw_clear(start, end):
    """DW images with Cloud Score+ attached; cloudy pixels masked; S2 NDVI/BSI added from the same scene."""
    dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(start, end)
    dw = dw.linkCollection(cs, ['cs_cdf']).linkCollection(s2, ['B2', 'B4', 'B8', 'B11'])
    def prep(im):
        clear = im.select('cs_cdf').gte(CS_MIN)
        b = im.select(['B2', 'B4', 'B8', 'B11']).divide(10000)
        ndvi = b.normalizedDifference(['B8', 'B4']).rename('ndvi')
        bsi = b.expression('((s+r)-(n+bl))/((s+r)+(n+bl))', {'s': b.select('B11'), 'r': b.select('B4'),
                                                         'n': b.select('B8'), 'bl': b.select('B2')}).rename('bsi')
        isbuilt = im.select('label').eq(6).rename('built_top')
        return (im.select(CLASSES).addBands([ndvi, bsi, isbuilt]).updateMask(clear)
                .set('month', ee.Date(im.get('system:time_start')).get('month')))
    return dw.map(prep)

# ---------- Step 1: which months are clear in both years ----------
rows = []
for y, (a, b) in YEARS.items():
    col = dw_clear(a, b)
    for m in range(1, 13):
        if y == '2026' and m == 12: continue
        mc = col.filter(ee.Filter.eq('month', m)).select('built')
        n = ee.Image(ee.Algorithms.If(mc.size().gt(0), mc.count(), ee.Image(0).rename('built')))
        med = n.unmask(0).reduceRegion(ee.Reducer.median(), villages.geometry(), 30, maxPixels=1e9).get('built')
        rows.append({'year': y, 'month': m, 'median_clear_obs': med})
for r in rows:                      # one request at a time (EE limits concurrent aggregations)
    r['median_clear_obs'] = ee.Number(r['median_clear_obs']).getInfo() or 0
    print(r['year'], r['month'], r['median_clear_obs'], flush=True)
by = {(r['year'], r['month']): r['median_clear_obs'] for r in rows}
MONTHS = [m for m in range(1, 12) if by[('2025', m)] >= MIN_CLEAR and by[('2026', m)] >= MIN_CLEAR]
for r in rows: r['selected'] = int(r['month'] in MONTHS)
with open(os.path.join(DATA, 'months_check.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('clear obs per month:', {k: v for k, v in by.items()})
print('SELECTED MONTHS (same in both years):', MONTHS)
assert MONTHS, 'no month has enough clear observations in both years'

# ---------- Step 2: yearly composites on the selected months ----------
def composite(y):
    col = dw_clear(*YEARS[y]).filter(ee.Filter.inList('month', MONTHS))
    med = col.select(CLASSES + ['ndvi', 'bsi']).median()
    freq = col.select('built_top').mean().rename('built_freq')
    n = col.select('built').count().rename('n_clear')
    img = med.addBands([freq, n])
    return img.rename([b + '_' + y for b in CLASSES + ['ndvi', 'bsi', 'built_freq', 'n_clear']])

dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region).select('DEM').mosaic() \
    .setDefaultProjection('EPSG:4326', None, 30)
slope = ee.Terrain.slope(dem).rename('slope_deg')
water = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).rename('water_occ')
ob3 = ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons').filterBounds(region) \
    .filter(ee.Filter.gte('confidence', 0.65))
ob3_img = ee.Image(0).paint(ob3, 1).rename('ob_v3')
obt = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(region) \
    .filterDate('2023-01-01', '2024-01-01').select('building_presence').mosaic().unmask(0).rename('ob_2023')

# three downloads per village (each stays under Earth Engine's 48 MB direct-download limit); same grid
GROUPS = {'y2025': composite('2025'), 'y2026': composite('2026'),
          'static': ee.Image.cat([slope, water, ob3_img, obt])}
bands = {}
for f in vfc['features']:
    name = f['properties']['village_name'].replace(' ', '_')
    geom = ee.Geometry(f['geometry'])
    for g, img in GROUPS.items():
        url = img.toFloat().clip(geom).getDownloadURL({'region': geom.bounds(), 'scale': 10, 'crs': 'EPSG:32643',
                                                       'format': 'GEO_TIFF', 'filePerBand': False})
        out = os.path.join(DATA, '%s_%s.tif' % (name, g))
        r = requests.get(url, timeout=900); r.raise_for_status()
        open(out, 'wb').write(r.content)
        print('saved', out, '%.1f MB' % (len(r.content) / 1e6))
for g, img in GROUPS.items(): bands[g] = img.bandNames().getInfo()
json.dump({'months': MONTHS, 'cs_min': CS_MIN, 'years': YEARS, 'bands': bands},
          open(os.path.join(DATA, 'extract_meta.json'), 'w'), indent=1)
