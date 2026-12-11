"""Desktop/Thrissur_5_Villages_Check/unsure.html: the user decides each UNSURE patch, looking at every Wayback photo (real capture
dates), Sentinel-2 monthly photos, and links to Google Earth (historical imagery), Google Maps, Bing Maps. Also unsure.kml for Google Earth Pro."""
import os, json, shutil
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.expanduser('~'), 'Desktop', 'Thrissur_5_Villages_Check')
P = json.load(open(os.path.join(H, 'photos.json'))); S2 = json.load(open(os.path.join(H, 's2.json')))
os.makedirs(os.path.join(OUT, 'unsure_photos'), exist_ok=True)
for f in os.listdir(os.path.join(H, 'photos')): shutil.copy2(os.path.join(H, 'photos', f), os.path.join(OUT, 'unsure_photos', f))
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(H, '..', 'outputs', 'cands.geojson')))['features']}
WHY = {'VAR-00012': 'Haze in the after photo; maybe new roofs in the upper part.', 'VAR-00021': 'After photo is hazy.', 'VAR-00022': 'After photo is hazy.',
       'VAR-00025': 'Maybe a small new white structure at the lower left.', 'PIL-00086': 'Maybe a new red roof in the middle.', 'PIL-00111': 'Maybe a small new roof at the top.',
       'PAL-00117': 'Building looks bigger; maybe a new foundation on the left.', 'PAL-00122': 'White roofs in the after photo; before photo shows grey there.',
       'PAL-00126': 'Maybe a new roof at the top of the patch.', 'THA-00169': 'Bright white roof at the bottom; before photo has grey roofs nearby.'}
items = []
for cid, d in P.items():
    d = dict(d); d['wayback'] = sorted(d['wayback'], key=lambda w: (w['captured'], w['release'])); d['s2'] = S2.get(cid, []); d['why'] = WHY.get(cid, '')
    items.append(d)
items.sort(key=lambda d: d['id'])
html = r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thrissur 5 villages: decide the unsure patches</title>
<style>
:root{--blue:#12357a;--line:#d5dcec;--bg:#f5f7fb}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:var(--bg);color:#1d2433;font-size:14px}
header{background:var(--blue);color:#fff;padding:12px 20px;position:sticky;top:0;z-index:5}header h1{margin:0;font-size:18px}header .sub{font-size:12px;opacity:.85;margin-top:3px}
header .bar{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap}header button{border:0;border-radius:6px;padding:6px 12px;background:#2b4c95;color:#fff;cursor:pointer}
main{padding:16px 20px 60px;max-width:1500px;margin:auto}
.help{background:#eef3fb;border:1px solid #c6d4ef;border-radius:8px;padding:10px 14px;margin-bottom:14px;line-height:1.55}
.card{background:#fff;border:2px solid var(--line);border-radius:10px;margin-bottom:22px;overflow:hidden}
.card.d-NEW,.card.d-CLEARED{border-color:#1a9850}.card.d-NO{border-color:#d6262f}.card.d-UNSURE{border-color:#7a7a7a}
.ch{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:9px 12px;background:#f0f3fa}.ch b{font-size:15px}
.why{padding:6px 12px;color:#8a5a00;font-size:13px}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:8px 12px}.cmp figure{margin:0}.cmp img{width:100%;border-radius:6px;display:block}
.cmp select{width:100%;margin-bottom:4px;padding:4px;font-size:13px}
.strip{display:flex;gap:6px;overflow-x:auto;padding:6px 12px 10px}.strip figure{margin:0;flex:0 0 auto;text-align:center;font-size:11px;color:#4a5570}
.strip img{height:120px;border-radius:4px;cursor:pointer;display:block;border:2px solid transparent}.strip img.sel{border-color:#f5c542}
.strip.s2 img{height:96px;image-rendering:pixelated}
h3{margin:8px 12px 0;font-size:13px;color:var(--blue)}
.links{padding:4px 12px 8px;display:flex;flex-wrap:wrap;gap:12px;font-size:13px}.links a{color:var(--blue)}
.btns{display:flex;gap:6px;padding:6px 12px 6px}.btns button{flex:1;border:1.5px solid var(--line);background:#fff;border-radius:6px;padding:8px 4px;cursor:pointer;font-weight:600}
.btns button.sel[data-l=NEW],.btns button.sel[data-l=CLEARED]{background:#1a9850;color:#fff}.btns button.sel[data-l=NO]{background:#d6262f;color:#fff}.btns button.sel[data-l=UNSURE]{background:#7a7a7a;color:#fff}
.note{padding:0 12px 12px}.note input{width:100%;padding:6px;border:1px solid var(--line);border-radius:6px}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.9);display:none;z-index:20;align-items:center;justify-content:center;flex-direction:column}#lb img{max-height:88vh;max-width:94vw}#lb div{color:#fff;margin-top:6px}
table{border-collapse:collapse;background:#fff}td,th{border:1px solid var(--line);padding:5px 9px}
</style></head><body>
<header><h1>Thrissur 5 neighbouring hilly villages: decide the 10 UNSURE patches</h1>
<div class="sub">Every photo I could find for each spot: all distinct Esri Wayback photos since 2022 (with the real capture date), Sentinel-2 every month (Oct 2024 – May 2026), plus links to Google Earth historical imagery, Google Maps and Bing Maps.</div>
<div class="bar"><span id="prog"></span><span style="flex:1"></span><button id="exp">Export my decisions (CSV)</button></div></header>
<main><div class="help"><b>How to decide.</b> The question is: did something get <b>built (NEW)</b> or <b>cleared (CLEARED)</b> inside the yellow line <b>between ~Feb 2025 and ~Apr 2026</b>?<br>
1. In the two big pictures, choose any BEFORE photo (captured before Mar 2025) and any AFTER photo (captured Jan 2026 or later). Click a small photo to zoom.<br>
2. Look at the Sentinel-2 row: a patch that suddenly turns brown/white and stays that way = clearing/construction (10 m pixels, so only big changes show).<br>
3. Still not sure? Open <b>Google Earth</b>, click the <b>clock icon (Historical imagery)</b> at the top and move the slider to 2025 and 2026 images. Or open <b>unsure.kml</b> in Google Earth Pro and use its clock (dated photos).<br>
4. Click NEW / CLEARED / NO CHANGE / STILL UNSURE. Your choice is saved in this browser. Export the CSV when done and tell me; I will update every table, KML and the Earth Engine map.</div>
<div id="list"></div></main><div id="lb"><img id="lbi"><div id="lbc"></div></div>
<script>
const U=/*DATA*/;const KEY='thr5_unsure_v1';let D=JSON.parse(localStorage.getItem(KEY)||'{}');const save=()=>localStorage.setItem(KEY,JSON.stringify(D));
const ge=u=>`https://earth.google.com/web/@${u.lat},${u.lon},60a,300d,35y,0h,0t,0r`;
const gm=u=>`https://www.google.com/maps/@${u.lat},${u.lon},90m/data=!3m1!1e3`;
const bing=u=>`https://www.bing.com/maps?cp=${u.lat}~${u.lon}&lvl=19&style=a`;
const wbv=(u,r)=>`https://livingatlas.arcgis.com/wayback/#mapCenter=${u.lon}%2C${u.lat}%2C18&mode=explore&active=${r}`;
const lab=w=>`${w.captured} (${(w.source||'').trim()||'source ?'}${w.res?', '+w.res+' m':''})`;
function pick(u,before){const ws=u.wayback;let c=before?ws.filter(w=>w.captured<'2025-03-15'):ws.filter(w=>w.captured>='2026-01-01');
  return (before?c[c.length-1]:c[0])||ws[before?0:ws.length-1]}
function render(){
  document.getElementById('prog').textContent=`Decided ${U.filter(u=>D[u.id]&&D[u.id].l).length} of ${U.length}`;
  document.getElementById('list').innerHTML=U.map(u=>{const d=D[u.id]||{},b=pick(u,1),a=pick(u,0);
  const opt=sel=>u.wayback.map(w=>`<option value="${w.file}" ${w.file===sel.file?'selected':''}>${lab(w)}</option>`).join('');
  return `<div class="card ${d.l?'d-'+d.l:''}" id="c-${u.id}"><div class="ch"><span><b>${u.id}</b> &nbsp; ${u.village} &nbsp; size ${u.px} px (${(u.px/100).toFixed(2)} ha)</span>
  <span>Simple-5 <b>${u.s5.toFixed(2)}</b> · RF-21 <b>${u.rf21.toFixed(2)}</b> · RF5 <b>${u.rf5.toFixed(2)}</b></span></div>
  <div class="why">Why I was unsure: ${u.why}</div>
  <div class="cmp"><figure><select data-k="b" data-id="${u.id}">${opt(b)}</select><img id="b-${u.id}" src="unsure_photos/${b.file}"></figure>
  <figure><select data-k="a" data-id="${u.id}">${opt(a)}</select><img id="a-${u.id}" src="unsure_photos/${a.file}"></figure></div>
  <h3>All ${u.wayback.length} different Esri Wayback photos of this spot (date = when the photo was taken)</h3>
  <div class="strip">${u.wayback.map(w=>`<figure><img src="unsure_photos/${w.file}" data-z="${w.file}" data-c="${u.id} · captured ${lab(w)} · Wayback release ${w.release}"><div>${w.captured}</div></figure>`).join('')}</div>
  <h3>Sentinel-2 every month (10 m pixels, cloud-cleaned)</h3>
  <div class="strip s2">${u.s2.map(m=>`<figure><img src="unsure_photos/${u.id}_s2_${m}.png" data-z="${u.id}_s2_${m}.png" data-c="${u.id} · Sentinel-2 ${m}"><div>${m}</div></figure>`).join('')}</div>
  <div class="links"><a target="_blank" href="${ge(u)}">Google Earth (then click the clock = historical imagery)</a><a target="_blank" href="${gm(u)}">Google Maps satellite</a>
  <a target="_blank" href="${bing(u)}">Bing Maps aerial</a><a target="_blank" href="${wbv(u,52304)}">Wayback viewer</a><span>${u.lat}, ${u.lon}</span></div>
  <div class="btns">${['NEW','CLEARED','NO','UNSURE'].map(l=>`<button data-id="${u.id}" data-l="${l}" class="${d.l===l?'sel':''}">${{NEW:'NEW (built)',CLEARED:'CLEARED',NO:'NO CHANGE',UNSURE:'STILL UNSURE'}[l]}</button>`).join('')}</div>
  <div class="note"><input data-id="${u.id}" placeholder="Your note (optional), e.g. 'new house, Google Earth Jan 2026'" value="${(d.n||'').replace(/"/g,'&quot;')}"></div></div>`}).join('');
  document.querySelectorAll('.btns button').forEach(x=>x.onclick=()=>{const id=x.dataset.id;D[id]=D[id]||{};D[id].l=D[id].l===x.dataset.l?'':x.dataset.l;save();render();document.getElementById('c-'+id).scrollIntoView({block:'center'})});
  document.querySelectorAll('.note input').forEach(x=>x.onchange=()=>{const id=x.dataset.id;D[id]=D[id]||{};D[id].n=x.value;save()});
  document.querySelectorAll('.cmp select').forEach(x=>x.onchange=()=>{document.getElementById(x.dataset.k+'-'+x.dataset.id).src='unsure_photos/'+x.value});
  document.querySelectorAll('[data-z]').forEach(x=>x.onclick=()=>{document.getElementById('lbi').src='unsure_photos/'+x.dataset.z;document.getElementById('lbc').textContent=x.dataset.c+'   (click to close)';document.getElementById('lb').style.display='flex'});
}
document.getElementById('lb').onclick=()=>document.getElementById('lb').style.display='none';
document.getElementById('exp').onclick=()=>{const r=['id,village,lat,lon,my_decision,note'].concat(U.map(u=>[u.id,u.village,u.lat,u.lon,(D[u.id]||{}).l||'','"'+((D[u.id]||{}).n||'').replace(/"/g,"'")+'"'].join(',')));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([r.join('\n')],{type:'text/csv'}));a.download='thrissur5_unsure_decisions.csv';a.click()};
render();
</script></body></html>'''
open(os.path.join(OUT, 'unsure.html'), 'w', encoding='utf8').write(html.replace('/*DATA*/', json.dumps(items)))
# KML of the 10 unsure patches for Google Earth Pro (its clock shows dated historical photos)
def ring(r): return ' '.join(f'{x:.6f},{y:.6f},0' for x, y in r)
def poly(g):
    ps = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
    return '<MultiGeometry>' + ''.join('<Polygon><outerBoundaryIs><LinearRing><coordinates>' + ring(p[0]) + '</coordinates></LinearRing></outerBoundaryIs></Polygon>' for p in ps) + '</MultiGeometry>'
k = ['<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Thrissur 5 – 10 unsure patches</name>',
     '<description>Use the clock (Historical Imagery) in Google Earth Pro to compare 2025 and 2026 photos.</description>',
     '<Style id="u"><LineStyle><color>ff00ebff</color><width>3</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>']
for d in items:
    k.append(f'<Placemark><name>{d["id"]}</name><description>{d["village"]}. {d["why"]}</description><styleUrl>#u</styleUrl>{poly(G[d["id"]])}</Placemark>')
k.append('</Document></kml>'); open(os.path.join(OUT, 'kml', 'unsure_10_patches.kml'), 'w', encoding='utf8').write('\n'.join(k))
print('saved', len(items), [len(d['wayback']) for d in items])
