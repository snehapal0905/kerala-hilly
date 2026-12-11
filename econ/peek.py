"""Feasibility peek only: night lights (VIIRS monthly) and Open Buildings Temporal growth for the hilly 5 villages."""
import ee, json, pandas as pd
ee.Initialize(project='dynamic-baseline')
g = json.load(open('C:/Users/Sneha/Downloads/wayanad_final/v4/hill/data/villages.geojson'))
feats = []
for f in g['features']:
    n = [v for v in f['properties'].values() if isinstance(v, str) and v in ('Maranalloor','Puthoor','Pilakkad','Velloor','Thirumittacode')]
    if n: feats.append(ee.Feature(ee.Geometry(f['geometry']), {'name': n[0]}))
fc = ee.FeatureCollection(feats)
print(ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').aggregate_array('system:index').getInfo()[-3:])
rows = []
for y in range(2014, 2027):
    c = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').filterDate(f'{y}-01-01', f'{y+1}-01-01').select('avg_rad')
    if c.size().getInfo() == 0: continue
    r = c.median().reduceRegions(fc, ee.Reducer.mean(), 463).getInfo()
    for f in r['features']: rows.append(dict(village=f['properties']['name'], year=y, ntl=f['properties'].get('mean'), months=c.size().getInfo()))
N = pd.DataFrame(rows).pivot(index='year', columns='village', values='ntl').round(2); print(N); N.to_csv('ntl_hilly5.csv')
OB = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1')
rows = []
for y in range(2016, 2024):
    im = OB.filterDate(f'{y}-01-01', f'{y+1}-01-01').mosaic().select('building_fractional_count').unmask(0)
    r = im.reduceRegions(fc, ee.Reducer.sum(), 4, tileScale=4).getInfo()
    for f in r['features']: rows.append(dict(village=f['properties']['name'], year=y, buildings=f['properties']['sum'] / 16))
B = pd.DataFrame(rows).pivot(index='year', columns='village', values='buildings').round(0); print(B); B.to_csv('ob_hilly5.csv')
