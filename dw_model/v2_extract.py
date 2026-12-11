"""v2 pipeline extract: dry-season (Jan-Mar) composites for 2023, 2025, 2026 on the 5 villages, same 10 m grid (EPSG:32643).
Per year: DW mean probs (built, trees, bare, crops, grass, shrub, water) over clear scenes, built-label frequency, per-month built (Jan/Feb/Mar),
S2 Cloud Score+ median reflectance (B2 B3 B4 B8 B11 B12), S1 VV/VH median.  Static: slope, Open Buildings v3, OB-temporal 2022/2023 presence + count.
-> data/<v>_v2_<year>.tif, data/<v>_v2_static.tif, data/v2_bands.json"""
import ee, json, os, sys, requests
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data')
ee.Initialize(project=sys.argv[1])
vfc = json.load(open(os.path.join(DATA, 'pilot_villages.geojson')))
region = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry'])) for f in vfc['features']]).geometry().bounds()
S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
CL = ['built', 'trees', 'bare', 'crops', 'grass', 'shrub_and_scrub', 'water']

def year_img(y):
    s, e = ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y, 4, 1)
    ids = S2.filterDate(s, e).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 35)).aggregate_array('system:index')
    dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(s, e).filter(ee.Filter.inList('system:index', ids))
    mean = dw.select(CL).mean().unmask(0).multiply(250).round().rename(['p_' + c for c in CL])
    freq = dw.map(lambda i: i.select('label').eq(6)).mean().unmask(0).multiply(250).round().rename('built_freq')
    n = dw.select('built').count().unmask(0).rename('n_dw')
    mon = []
    for m in (1, 2, 3):
        ms = ee.Date.fromYMD(y, m, 1)
        mon.append(dw.filterDate(ms, ms.advance(1, 'month')).select('built').mean().unmask(0).multiply(250).round().rename('built_m%d' % m))
    dwpart = ee.Image.cat([mean, freq, n] + mon).toUint16()
    s2 = S2.filterDate(s, e).linkCollection(CS, ['cs_cdf']).map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)))
    refl = s2.select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12']).median().unmask(0).toUint16()
    s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region).filterDate(s, e).filter(ee.Filter.eq('instrumentMode', 'IW')) \
        .select(['VV', 'VH']).median().multiply(10).add(300).unmask(0).toUint16()
    return ee.Image.cat([dwpart, refl, s1])

dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region).select('DEM').mosaic().setDefaultProjection('EPSG:4326', None, 30)
slope = ee.Terrain.slope(dem).multiply(10).round().rename('slope_x10')
ob3 = ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons').filterBounds(region).filter(ee.Filter.gte('confidence', 0.65))
ob3_img = ee.Image(0).paint(ob3, 1).rename('ob_v3')
def obt(y, band, name, k):
    return ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(region) \
        .filterDate('%d-01-01' % y, '%d-01-01' % (y + 1)).select(band).mosaic().unmask(0).multiply(k).round().rename(name)
static = ee.Image.cat([slope, ob3_img, obt(2022, 'building_presence', 'obp_2022', 250), obt(2023, 'building_presence', 'obp_2023', 250),
                       obt(2022, 'building_fractional_count', 'obc_2022', 1000), obt(2023, 'building_fractional_count', 'obc_2023', 1000)]).toUint16()
GROUPS = {'v2_2023': year_img(2023), 'v2_2025': year_img(2025), 'v2_2026': year_img(2026), 'v2_static': static}
json.dump({k: v.bandNames().getInfo() for k, v in GROUPS.items()}, open(os.path.join(DATA, 'v2_bands.json'), 'w'), indent=1)
only = sys.argv[2:]  # optional village filter
for f in vfc['features']:
    name = f['properties']['village_name'].replace(' ', '_'); geom = ee.Geometry(f['geometry'])
    if only and name not in only: continue
    for g, img in GROUPS.items():
        out = os.path.join(DATA, '%s_%s.tif' % (name, g))
        if os.path.exists(out): continue
        url = img.clip(geom).getDownloadURL({'region': geom.bounds(), 'scale': 10, 'crs': 'EPSG:32643', 'format': 'GEO_TIFF', 'filePerBand': False})
        r = requests.get(url, timeout=900); r.raise_for_status()
        open(out, 'wb').write(r.content); print('saved', name, g, '%.1f MB' % (len(r.content) / 1e6), flush=True)
