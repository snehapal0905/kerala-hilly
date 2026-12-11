"""v3 extract. P0 = Nov 2024-Mar 2025, P1 = Nov 2025-Mar 2026.
Per period: DW monthly mean built and trees (5 months, clear scenes <35% cloud), S2 CS+ median B2 B3 B4 B8 B11 B12, S1 VV VH median.
Static: slope, Open Buildings v3 (conf>=0.65), Open Buildings temporal 2023 presence.  10 m, EPSG:32643.
usage: python extract.py <ee_project>   (villages from data/villages.geojson)"""
import ee, json, os, sys, requests
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, 'data')
ee.Initialize(project=sys.argv[1])
V = json.load(open(os.path.join(D, 'villages.geojson')))
region = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry'])) for f in V['features']]).geometry().bounds()
S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
MONTHS = {'P0': [(2024, 11), (2024, 12), (2025, 1), (2025, 2), (2025, 3)], 'P1': [(2025, 11), (2025, 12), (2026, 1), (2026, 2), (2026, 3)]}
def period(p):
    ms = MONTHS[p]; s = ee.Date.fromYMD(*ms[0], 1); e = ee.Date.fromYMD(*ms[-1], 1).advance(1, 'month')
    ids = S2.filterDate(s, e).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 35)).aggregate_array('system:index')
    dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(s, e).filter(ee.Filter.inList('system:index', ids))
    bands = []
    for y, m in ms:
        a = ee.Date.fromYMD(y, m, 1); c = dw.filterDate(a, a.advance(1, 'month'))
        mm = c.select(['built', 'trees']).mean()
        # 255 = no clear scene that month
        bands += [mm.select('built').multiply(250).round().unmask(255).rename('b_%02d' % m), mm.select('trees').multiply(250).round().unmask(255).rename('t_%02d' % m)]
    s2 = S2.filterDate(s, e).linkCollection(CS, ['cs_cdf']).map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)))
    refl = s2.select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12']).median().unmask(0)
    s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region).filterDate(s, e).filter(ee.Filter.eq('instrumentMode', 'IW')) \
        .select(['VV', 'VH']).median().multiply(10).add(300).unmask(0)
    return ee.Image.cat(bands + [refl, s1]).toUint16()
dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region).select('DEM').mosaic().setDefaultProjection('EPSG:4326', None, 30)
ob3 = ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons').filterBounds(region).filter(ee.Filter.gte('confidence', 0.65))
obt = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(region).filterDate('2023-01-01', '2024-01-01').select('building_presence').mosaic().unmask(0)
static = ee.Image.cat([ee.Terrain.slope(dem).multiply(10).round().rename('slope_x10'), ee.Image(0).paint(ob3, 1).rename('ob_v3'),
                       obt.multiply(250).round().rename('obp_2023')]).toUint16()
G = {'P0': period('P0'), 'P1': period('P1'), 'static': static}
json.dump({k: v.bandNames().getInfo() for k, v in G.items()}, open(os.path.join(D, 'bands.json'), 'w'), indent=1)
for f in V['features']:
    n = f['properties']['name'].replace(' ', '_'); g = ee.Geometry(f['geometry'])
    for k, img in G.items():
        out = os.path.join(D, '%s_%s.tif' % (n, k))
        if os.path.exists(out): continue
        url = img.clip(g).getDownloadURL({'region': g.bounds(), 'scale': 10, 'crs': 'EPSG:32643', 'format': 'GEO_TIFF', 'filePerBand': False})
        r = requests.get(url, timeout=900); r.raise_for_status(); open(out, 'wb').write(r.content); print('saved', n, k, len(r.content) // 1000, 'kB', flush=True)
