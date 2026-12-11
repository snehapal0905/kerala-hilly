"""Photo check of stricter new-built rules B and C (random 20 hexes each)."""
import os, io, math, json, re, requests, pandas as pd, h3
from PIL import Image, ImageDraw, ImageFont
OUT='outputs'; D=os.path.join(OUT,'strict_chips'); os.makedirs(D,exist_ok=True)
cols=['village','h3_r11','built_2025','built_2026','crops_2025','crops_2026','built_freq_2025','built_freq_2026','valid']
v=pd.read_csv(os.path.join(OUT,'pixel_table.csv.gz'),usecols=cols); v=v[v.valid]
A=(v.built_2025<0.15)&(v.built_2026>=0.3)&(v.crops_2026<v.crops_2025)
B=A&(v.built_freq_2025<0.1)
C=(v.built_2025<0.1)&(v.built_2026>=0.35)&(v.built_freq_2025==0)&(v.built_freq_2026>=0.3)
def hexes(c):
    g=v[c].groupby(['h3_r11','village']).size().reset_index(name='n'); return g[g.n>=2]
hc=hexes(C); hb=hexes(B); hb=hb[~hb.h3_r11.isin(hc.h3_r11)]
samp=pd.concat([hc.sample(min(20,len(hc)),random_state=1).assign(rule='C'),hb.sample(20,random_state=1).assign(rule='B_only')])
wb=json.load(open(os.path.join(OUT,'wayback.json'))); BEF,AFT=wb['wayback_before'],wb['wayback_after']
S=requests.Session(); S.headers['User-Agent']='geo-research-client'; Z,N=18,2; font=ImageFont.load_default(size=18)
def txy(la,lo): n=2**Z; return (lo+180)/360*n,(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n
def chip(rid,la,lo,ring):
    fx,fy=txy(la,lo); x0,y0=int(fx-N/2+.5),int(fy-N/2+.5); im=Image.new('RGB',(256*N,256*N),(40,40,40))
    for dx in range(N):
        for dy in range(N):
            r=S.get('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/%s/%d/%d/%d'%(rid,Z,y0+dy,x0+dx),timeout=60)
            if r.ok and r.content[:2] in (b'\xff\xd8',b'\x89P'): im.paste(Image.open(io.BytesIO(r.content)).convert('RGB'),(dx*256,dy*256))
    ImageDraw.Draw(im).polygon([((txy(a,o)[0]-x0)*256,(txy(a,o)[1]-y0)*256) for a,o in ring],outline=(255,40,40),width=3); return im
rows=[]
for i,r in enumerate(samp.itertuples(),1):
    la,lo=h3.cell_to_latlng(r.h3_r11); ring=h3.cell_to_boundary(r.h3_r11)
    p=[chip(BEF[1],la,lo,ring),chip(AFT[1],la,lo,ring)]; W=512
    o=Image.new('RGB',(W*2+8,W+30),'white'); o.paste(p[0],(0,0)); o.paste(p[1],(W+8,0))
    ImageDraw.Draw(o).text((6,W+6),'S%02d rule %s | %s | %d px | %.5f,%.5f'%(i,r.rule,r.village,r.n,la,lo),fill='black',font=font)
    nm='S%02d_%s.jpg'%(i,r.h3_r11); o.save(os.path.join(D,nm),quality=85)
    rows.append(dict(n=i,h3_r11=r.h3_r11,village=r.village,rule=r.rule,n_px=r.n,lat=round(la,6),lon=round(lo,6),image=nm,label=''))
pd.DataFrame(rows).to_csv(os.path.join(OUT,'strict_label_sheet.csv'),index=False)
ims=[Image.open(os.path.join(D,x['image'])) for x in rows]
for k in range(0,len(ims),4):
    g=ims[k:k+4]; w,h=g[0].size; s=.72; W2,H2=int(w*s),int(h*s); o=Image.new('RGB',(W2,H2*len(g)),'white')
    for j,im in enumerate(g): o.paste(im.resize((W2,H2)),(0,j*H2))
    o.save(os.path.join(OUT,'sheets','strict_%02d.jpg'%(k//4+1)),quality=80)
print(len(rows),'chips; C hexes',len(hc),'B-only hexes',len(hb))
