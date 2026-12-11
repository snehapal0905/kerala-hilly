"""Before/after high-resolution images (Esri World Imagery Wayback) for every kept site."""
import csv, json, math, os, re, io, requests
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.expanduser('~/Downloads/wayanad_final/outputs')
IMG = os.path.join(OUT, 'before_after_images'); os.makedirs(IMG, exist_ok=True)
S = requests.Session(); S.headers['User-Agent'] = 'geo-research-client'

cfg = S.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json', timeout=60).json()
rel = sorted((re.search(r'(\d{4}-\d{2}-\d{2})', v['itemTitle']).group(1), k) for k, v in cfg.items())
BEFORE = [r for r in rel if r[0] <= '2024-11-30'][-1]     # last release before the change season
AFTER = rel[-1]                                             # latest release
print('Wayback before:', BEFORE, '| after:', AFTER)
Z, N = 18, 3

def tile_xy(lat, lon, z):
    n = 2 ** z; x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y

def chip(release, lat, lon):
    fx, fy = tile_xy(lat, lon, Z); cx, cy = int(fx), int(fy)
    im = Image.new('RGB', (256 * N, 256 * N))
    for dx in range(N):
        for dy in range(N):
            u = ('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/'
                 'default028mm/MapServer/tile/%s/%d/%d/%d' % (release, Z, cy + dy - 1, cx + dx - 1))
            r = S.get(u, timeout=60)
            if r.ok and r.content[:2] in (b'\xff\xd8', b'\x89P'):
                im.paste(Image.open(io.BytesIO(r.content)).convert('RGB'), (dx * 256, dy * 256))
    px = ((fx - cx + 1) * 256, (fy - cy + 1) * 256)
    return im, px

font = ImageFont.load_default(size=20) if hasattr(ImageFont, 'load_default') else None
rows = [r for r in csv.DictReader(open(os.path.join(OUT, 'WAYANAD_production_05_sites_all_table.csv'), encoding='utf-8'))
        if r['status'] == 'kept']
index = []
for r in rows:
    lat, lon = float(r['lat']), float(r['lon'])
    mpp = 156543.03 * math.cos(math.radians(lat)) / 2 ** Z
    rad = max(math.sqrt(float(r['area_m2']) / math.pi) / mpp + 12, 20)
    panels = []
    for lab, (date, rid) in (('BEFORE  Wayback ' + BEFORE[0], BEFORE), ('AFTER  Wayback ' + AFTER[0], AFTER)):
        im, (x, y) = chip(rid, lat, lon)
        d = ImageDraw.Draw(im)
        d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=(255, 30, 30), width=4)
        d.rectangle([0, 0, 768, 34], fill=(0, 0, 0)); d.text((8, 6), lab, fill='white', font=font)
        panels.append(im)
    out = Image.new('RGB', (768 * 2 + 10, 768 + 44), 'white')
    out.paste(panels[0], (0, 0)); out.paste(panels[1], (778, 0))
    ImageDraw.Draw(out).text((8, 774), '%s | Tier %s | %s (%s) | %.0f m2 | change month %s | %.5f, %.5f' % (
        r['site_id'], r['tier'], r['village_name'], r['pincode'], float(r['area_m2']), r['change_month'], lat, lon),
        fill='black', font=font)
    name = '%s_tier%s_%s.jpg' % (r['site_id'], r['tier'], re.sub(r'\W+', '_', r['village_name']))
    out.save(os.path.join(IMG, name), quality=85)
    index.append({'site_id': r['site_id'], 'tier': r['tier'], 'village_name': r['village_name'], 'image': name,
                  'wayback_before': BEFORE[0], 'wayback_after': AFTER[0]})
    print('saved', name)
json.dump({'before': BEFORE, 'after': AFTER}, open(os.path.join(OUT, 'wayback_releases.json'), 'w'))
with open(os.path.join(IMG, 'index.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(index[0].keys())); w.writeheader(); w.writerows(index)
