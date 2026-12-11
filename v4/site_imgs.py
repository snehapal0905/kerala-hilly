"""Images for the Kerala built-up website -> Desktop/Kerala_Builtup_Website/img"""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP, Patch
from shapely.geometry import shape
from PIL import Image, ImageDraw, ImageFont
import maps
OUT = 'C:/Users/Sneha/OneDrive/Desktop/Kerala_Builtup_Website/img'; H = os.path.dirname(os.path.abspath(__file__))
# ---- map of every village group
GRP = [('../v3/data', '#1f6fd1', 'Test 1 (training)'), ('../v3b/data', '#7a3fc2', 'Test 2'), ('../v3c/data', '#e08a00', 'Test 3'),
       ('hill/data', '#d6262f', 'Hilly 5'), ('thr5/data', '#1a9e5a', 'Thrissur 5'), ('new5/data', '#111111', 'New hilly 5 (final test)')]
fig, ax = plt.subplots(figsize=(6.2, 8.2), dpi=160); maps.basemap(ax, 74.75, 8.15, 77.55, 12.85, 8)
seen = set()
for d, c, l in GRP:
    for f in json.load(open(os.path.join(H, d, 'villages.geojson')))['features']:
        g = shape(f['geometry']); n = f['properties']['name']
        for p in maps.polys(g): ax.add_patch(MP(np.asarray(p.exterior.coords), fc=c, ec='k', lw=.3, zorder=3))
        k = (n, round(g.centroid.x, 2))
        ax.plot(g.centroid.x, g.centroid.y, 'o', ms=5.5, mfc=c, mec='white', mew=.9, zorder=4)
ax.add_patch(plt.Circle((76.08, 11.68), .28, fc='none', ec='#555', ls='--', lw=1.2, zorder=3))
ax.annotate('Wayanad district\n(first attempt)', (76.08, 11.68), xytext=(18, 18), textcoords='offset points', fontsize=7, bbox=dict(fc='white', ec='none', alpha=.8))
ax.legend(handles=[Patch(fc=c, ec='k', label=l) for _, c, l in GRP], loc='lower left', fontsize=7.5, framealpha=.92)
ax.set_xticks([]); ax.set_yticks([]); fig.tight_layout(); fig.savefig(f'{OUT}/map.jpg', pil_kwargs=dict(quality=85)); plt.close(fig)
# ---- before/after strips from the new-5 test
D = pd.read_csv('new5/outputs/labels_scored.csv'); CH = 'new5/outputs/chips'
D['real'] = D.label.isin(['NEW', 'CLEARED'])
try: F = ImageFont.truetype('arial.ttf', 15); FB = ImageFont.truetype('arialbd.ttf', 15)
except Exception: F = FB = ImageFont.load_default()
def strip(rows, name):
    W = 260; im = Image.new('RGB', (len(rows) * (W + 10) - 10, 2 * W + 70), 'white'); d = ImageDraw.Draw(im)
    for i, r in enumerate(rows):
        x = i * (W + 10)
        d.text((x + 2, 2), f'{r.id} ({r.village})', font=FB, fill='black')
        d.text((x + 2, 22), f'{r.label}  |  score {r.score:.2f}', font=F, fill='#333')
        im.paste(Image.open(f'{CH}/{r.id}_b.jpg').resize((W, W)), (x, 45)); im.paste(Image.open(f'{CH}/{r.id}_a.jpg').resize((W, W)), (x, 50 + W))
    im.save(f'{OUT}/{name}.jpg', quality=82)
pick = lambda q, ids: [D.set_index('id').loc[i].rename(i).pipe(lambda s: s.to_frame().T.assign(id=i).iloc[0]) for i in ids]
tp = D[(D.score >= .39) & D.real].sort_values('score', ascending=False)
fp = D[(D.score >= .39) & (D.label == 'NO')].sort_values('score', ascending=False)
fn = D[(D.score < .39) & D.real].sort_values('score')
strip([r for _, r in tp.iloc[[0, 3, 6, 9]].iterrows()], 'ex_tp'); strip([r for _, r in fp.iloc[[0, 2, 4, 6]].iterrows()], 'ex_fp'); strip([r for _, r in fn.iloc[[0, 2, 4, 6]].iterrows()], 'ex_fn')
print(tp.id.iloc[[0,3,6,9]].tolist(), fp.id.iloc[[0,2,4,6]].tolist(), fn.id.iloc[[0,2,4,6]].tolist())
# ---- Wayanad example
Image.open('../outputs/before_after_images/WYD-00063_tierB_Panamaram.jpg').resize((1100, 578)).save(f'{OUT}/wayanad.jpg', quality=80)
for f in os.listdir(OUT): print(f, os.path.getsize(f'{OUT}/{f}') // 1000, 'kB')
