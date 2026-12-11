"""Desktop/Hilly_Change_Check/review_thrissur4.html: blind re-check of the 164 FN + FP patches (RF5 x TS geo mean at 0.39), photos loaded LIVE from Esri Wayback (nothing downloaded).
Each card: before / after maps (synced), dropdown of every Wayback release since 2022, yellow patch outline, links to Google Earth/Maps/Bing."""
import os, json, pandas as pd
H = 'C:/Users/Sneha/Downloads/wayanad_final/v4/hill/unsure'; N5 = 'C:/Users/Sneha/Downloads/wayanad_final/v4/thr5'; D = 'C:/Users/Sneha/OneDrive/Desktop/New5_Review'
E = pd.read_csv(N5 + '/outputs/scores_v2.csv').merge(pd.read_csv(N5 + '/outputs/labels.csv')[['id', 'label']], on='id'); E = E[(E.village != 'Pilakkad') & (E.label != 'UNSURE')]
E['y'] = E.label.isin(['NEW', 'CLEARED', 'EXTENSION']).astype(int); E = E[E.flag != E.y].drop(columns=['lat', 'lon', 'px'])
L = pd.read_csv(N5 + '/outputs/cands.csv')[['id', 'lat', 'lon', 'px']]; S = E[['id', 'village']].merge(L, on='id')
U = S.sample(frac=1, random_state=7)
G = {f['properties']['id']: f['geometry'] for f in json.load(open(N5 + '/outputs/cands.geojson'))['features']}
V = {f['properties']['name']: f['properties'] for f in json.load(open(N5 + '/data/villages.geojson'))['features']}
C = json.load(open(os.path.join(H, 'wbconfig.json')))
REL = sorted([(x['itemTitle'][-11:-1], k) for k, x in C.items() if x['itemTitle'][-11:-1] >= '2022-01-01'])
items = [dict(id=r.id, village=r.village, lat=r.lat, lon=r.lon, px=int(r.px), g=G[r.id], b=V[r.village]['before_rid'], a=V[r.village]['after_rid'],
              bd=V[r.village]['before_date'], ad=V[r.village]['after_date']) for r in U.itertuples()]
html = r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thrissur hilly villages: blind check of 34 patches</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:#f5f7fb;color:#1d2433;font-size:14px}
header{background:#12357a;color:#fff;padding:12px 20px;position:sticky;top:0;z-index:1000}header h1{margin:0;font-size:18px}header .sub{font-size:12px;opacity:.85;margin-top:3px}
header .bar{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;align-items:center}header button,header select{border:0;border-radius:6px;padding:6px 12px;background:#2b4c95;color:#fff;cursor:pointer}
main{padding:16px 20px 60px;max-width:1400px;margin:auto}
.help{background:#eef3fb;border:1px solid #c6d4ef;border-radius:8px;padding:10px 14px;margin-bottom:14px;line-height:1.55}
.card{background:#fff;border:3px solid #d5dcec;border-radius:10px;margin-bottom:22px;overflow:hidden}
.card.d-NEW,.card.d-EXTENSION,.card.d-CLEARED{border-color:#1a9850}.card.d-REPAINT{border-color:#e08a00}.card.d-OUTSIDE{border-color:#8a5a00}.card.d-NO{border-color:#d6262f}.card.d-UNSURE{border-color:#7a7a7a}
.ch{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:9px 12px;background:#f0f3fa}.ch b{font-size:15px}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:8px 12px}.cmp select{width:100%;margin-bottom:4px;padding:4px}
.map{height:420px;border-radius:6px;background:#ccc}
.links{padding:4px 12px;display:flex;gap:14px;flex-wrap:wrap;font-size:13px}
.btns{padding:8px 12px;display:flex;gap:8px;flex-wrap:wrap}.btns button{padding:8px 16px;border-radius:6px;border:1px solid #9aa7c2;background:#fff;cursor:pointer;font-weight:600}
.btns button.sel[data-l=NEW],.btns button.sel[data-l=EXTENSION],.btns button.sel[data-l=CLEARED]{background:#1a9850;color:#fff}.btns button.sel[data-l=REPAINT]{background:#e08a00;color:#fff}.btns button.sel[data-l=OUTSIDE]{background:#8a5a00;color:#fff}.btns button.sel[data-l=NO]{background:#d6262f;color:#fff}.btns button.sel[data-l=UNSURE]{background:#7a7a7a;color:#fff}
.note{padding:0 12px 12px}.note input{width:100%;padding:6px}
</style></head><body>
<header><h1>Thrissur hilly villages (Arangottukara, Pallur, Thalassery, Varavoor): blind check of 34 patches</h1>
<div class="sub">Photos load live from Esri Wayback (nothing downloaded). Your marks are saved in this browser.</div>
<div class="bar"><span id="prog"></span><select id="fv"><option value="">All villages</option></select><select id="fd"><option value="">All</option><option value="todo">Not decided yet</option></select><span style="flex:1"></span><button id="exp">Export my decisions (CSV)</button></div></header>
<main><div class="help"><b>Why this page:</b> these 34 patches are where the model and my photo label disagree. Your answer decides the final precision and recall. The model score and my label are hidden, so you judge only from the photos.<br><br>
<b>Question for each patch:</b> inside the <b>yellow line</b>, did something change between the <b>left photo (BEFORE, ~Feb 2025)</b> and the <b>right photo (AFTER, ~Apr/May 2026)</b>?<br><br>
<b>Which button to click:</b><br>
&bull; <b>NEW (built)</b>: a new building, roof or concrete structure appears inside the line.<br>
&bull; <b>EXTENSION</b>: an existing house got bigger (new room, new floor area). Counts as change.<br>
&bull; <b>CLEARED</b>: trees or plants removed and bare soil or a construction site appears. Counts as change.<br>
&bull; <b>SAME HOUSE, only repainted / new roof</b>: the building was already there, only its colour or roof sheet changed. Counts as NO change.<br>
&bull; <b>BUILT JUST OUTSIDE the yellow line</b>: the new building is next to the line, not inside it. Counts as NO change.<br>
&bull; <b>NO CHANGE</b>: nothing new inside the line (only shadow, haze, crops or tree colour differ).<br>
&bull; <b>STILL UNSURE</b>: photos are hazy or you cannot tell even after trying other dates.<br><br>
<b>Tips:</b> both maps move and zoom together. Use the dropdown above a map to try another Wayback date (useful when a photo is hazy). For a second opinion open <b>Google Earth</b> and click the clock (historical imagery).<br>
<b>Your marks save automatically in this browser.</b> Use the "Not decided yet" filter to see what is left. When all 34 are done, click <b>Export my decisions (CSV)</b> (top right) and tell me; I will compute the new precision and recall.</div>
<div id="list"></div></main>
<script>
const U=/*DATA*/;const REL=/*REL*/;const KEY='thr4_review_v1';let D=JSON.parse(localStorage.getItem(KEY)||'{}');const save=()=>localStorage.setItem(KEY,JSON.stringify(D));
const T=r=>`https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/${r}/{z}/{y}/{x}`;
const ge=u=>`https://earth.google.com/web/@${u.lat},${u.lon},60a,300d,35y,0h,0t,0r`,gm=u=>`https://www.google.com/maps/@${u.lat},${u.lon},90m/data=!3m1!1e3`,
bing=u=>`https://www.bing.com/maps?cp=${u.lat}~${u.lon}&lvl=19&style=a`,wbv=(u,r)=>`https://livingatlas.arcgis.com/wayback/#mapCenter=${u.lon}%2C${u.lat}%2C18&mode=explore&active=${r}`;
const NAME={NEW:'NEW (built)',EXTENSION:'EXTENSION (house got bigger)',CLEARED:'CLEARED',REPAINT:'SAME HOUSE, only repainted / new roof',OUTSIDE:'BUILT JUST OUTSIDE the yellow line',NO:'NO CHANGE',UNSURE:'STILL UNSURE'};const M={};
[...new Set(U.map(u=>u.village))].forEach(v=>document.getElementById('fv').innerHTML+=`<option>${v}</option>`);
function opts(sel){return REL.map(([d,r])=>`<option value="${r}" ${r==sel?'selected':''}>Wayback ${d}</option>`).join('')}
function prog(){document.getElementById('prog').textContent=`Decided ${U.filter(u=>D[u.id]&&D[u.id].l).length} of ${U.length}`}
function card(u){const d=D[u.id]||{};return `<div class="card ${d.l?'d-'+d.l:''}" id="c-${u.id}"><div class="ch"><span><b>${u.id}</b> &nbsp; ${u.village} &nbsp; size ${u.px} px (${(u.px/100).toFixed(2)} ha)</span>
 <span>Blind check: no model score or earlier label shown</span></div>
 <div class="cmp"><div><select data-s="b" data-id="${u.id}">${opts(u.b)}</select><div class="map" id="mb-${u.id}"></div></div>
 <div><select data-s="a" data-id="${u.id}">${opts(u.a)}</select><div class="map" id="ma-${u.id}"></div></div></div>
 <div class="links"><a target="_blank" href="${ge(u)}">Google Earth (click the clock for historical imagery)</a><a target="_blank" href="${gm(u)}">Google Maps satellite</a>
 <a target="_blank" href="${bing(u)}">Bing Maps aerial</a><a target="_blank" href="${wbv(u,u.b)}">Wayback viewer</a><span>${u.lat}, ${u.lon}</span></div>
 <div class="btns">${Object.keys(NAME).map(l=>`<button data-id="${u.id}" data-l="${l}" class="${d.l===l?'sel':''}">${NAME[l]}</button>`).join('')}</div>
 <div class="note"><input data-id="${u.id}" placeholder="Your note (optional)" value="${(d.n||'').replace(/"/g,'&quot;')}"></div></div>`}
function mk(u){if(M[u.id])return;const ll=[u.lat,u.lon];const mp={};
 for(const s of ['b','a']){const m=L.map(`m${s}-${u.id}`,{zoomControl:true,attributionControl:false,maxZoom:20}).setView(ll,18);
  m._t=L.tileLayer(T(u[s]),{maxZoom:20,maxNativeZoom:19}).addTo(m);
  L.geoJSON(u.g,{style:{color:'#ffeb00',weight:2,fill:false}}).addTo(m);mp[s]=m}
 let lock=false;const sync=(x,y)=>x.on('move',()=>{if(lock)return;lock=true;y.setView(x.getCenter(),x.getZoom(),{animate:false});lock=false});
 sync(mp.b,mp.a);sync(mp.a,mp.b);M[u.id]=mp}
function render(){const fv=document.getElementById('fv').value,fd=document.getElementById('fd').value;
 Object.values(M).forEach(p=>{p.a.remove();p.b.remove()});for(const k in M)delete M[k];
 const S=U.filter(u=>(!fv||u.village===fv)&&(!fd||!(D[u.id]&&D[u.id].l)));
 document.getElementById('list').innerHTML=S.map(card).join('')||'<p>Nothing here.</p>';prog();
 const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){mk(U.find(u=>u.id===e.target.id.slice(2)));io.unobserve(e.target)}}),{rootMargin:'400px'});
 document.querySelectorAll('.card').forEach(c=>io.observe(c))}
document.getElementById('list').addEventListener('click',e=>{const x=e.target.closest('.btns button');if(!x)return;const id=x.dataset.id;D[id]=D[id]||{};
 D[id].l=D[id].l===x.dataset.l?'':x.dataset.l;save();const c=document.getElementById('c-'+id);c.className='card '+(D[id].l?'d-'+D[id].l:'');
 c.querySelectorAll('.btns button').forEach(b=>b.classList.toggle('sel',b.dataset.l===D[id].l));prog()});
document.getElementById('list').addEventListener('change',e=>{const x=e.target;const id=x.dataset.id;
 if(x.tagName==='SELECT'){const p=M[id];if(p){const m=p[x.dataset.s];m._t.setUrl(T(x.value))}}
 else if(x.tagName==='INPUT'){D[id]=D[id]||{};D[id].n=x.value;save()}});
document.getElementById('fv').onchange=render;document.getElementById('fd').onchange=render;
document.getElementById('exp').onclick=()=>{const r=['id,village,lat,lon,my_decision,note'].concat(U.map(u=>[u.id,u.village,u.lat,u.lon,(D[u.id]||{}).l||'','"'+((D[u.id]||{}).n||'').replace(/"/g,"'")+'"'].join(',')));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([r.join('\n')],{type:'text/csv'}));a.download='thr4_review.csv';a.click()};
render();
</script></body></html>'''
open(os.path.join(D, 'review_thrissur4.html'), 'w', encoding='utf8').write(html.replace('/*DATA*/', json.dumps(items)).replace('/*REL*/', json.dumps(REL)))
print('saved', len(items))
