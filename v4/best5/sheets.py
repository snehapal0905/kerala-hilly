import os, pandas as pd
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'outputs'); SD = os.path.join(O, 'lsheets'); os.makedirs(SD, exist_ok=True)
S = pd.read_csv(os.path.join(O, 'sample.csv'))
for k in range(0, len(S), 8):
    sh = Image.new('RGB', (1040, 4 * 275 + 10), 'white'); d = ImageDraw.Draw(sh)
    for j, (i, r) in enumerate(S.iloc[k:k + 8].iterrows()):
        x = (j % 2) * 520; yy = (j // 2) * 275
        d.text((x + 4, yy + 4), f'{r.id}  #{i}', fill='black')
        for t, dx in (('b', 0), ('a', 255)):
            sh.paste(Image.open(os.path.join(O, 'chips', f'{r.id}_{t}.jpg')).resize((250, 250)), (x + dx, yy + 22))
    sh.save(os.path.join(SD, f's{k // 8:02d}.jpg'), quality=85)
print('sheets', (len(S) + 7) // 8)
