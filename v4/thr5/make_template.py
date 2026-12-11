"""Turn the hilly checker template into the Thrissur-5 page (3 models: Simple-5 main, RF-21, RF5; map/KML tab). -> thr5_template.html"""
import os, re
H = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(H, '..', 'checker_template.html'), encoding='utf8').read()
def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:80]); t = t.replace(a, b)
MODELS_JS = "const MS=[['Simple-5','s5'],['RF-21','rf21'],['RF5','rf5']];"
rep('<title>Hilly villages: check flagged changes (2025 to 2026)</title>', '<title>Thrissur: 5 neighbouring hilly villages – change check (2025 to 2026)</title>')
rep('.t-both{background:#6a3d9a}.t-rf21{background:#1f5fbf}.t-rf5{background:#e08a00}.t-none{background:#9aa3b5}',
    '.t-flag{background:#1a7f37}.t-none{background:#9aa3b5}.chips span{border-radius:4px;padding:1px 6px;font-size:11px;margin-left:4px;background:#eef1f7}.chips span.on{background:#1f5fbf;color:#fff}\n'
    '.legend span{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:middle;margin-right:6px}')
rep('<h1>Hilly villages: check every candidate change (before ~Feb 2025 vs after ~Apr/May 2026)</h1>',
    '<h1>Thrissur district: 5 neighbouring hilly villages that touch each other (before 3 Feb 2025 vs after 5 May 2026)</h1>')
rep('<div class="sub">All 840 candidate patches in 5 hilly villages. Mark each one. The results table updates from your marks.</div>',
    '<div class="sub">Arangottukara, Pallur, Thalassery, Pilakkad, Varavoor – one connected block of about 24 km². All 178 candidate patches. Main model = Simple-5 (5 features, flag at 0.7), compared with RF-21 and RF5.</div>')
rep('<option value="rf21">flagged by RF-21</option><option value="rf5">flagged by RF5</option><option value="both">flagged by both</option><option value="none">not flagged by any model</option>',
    '<option value="s5">flagged by Simple-5 (0.7)</option><option value="rf21">flagged by RF-21 (0.5)</option><option value="rf5">flagged by RF5 (0.5)</option><option value="none">not flagged by any model</option>')
rep("const KEY='hilly_change_marks_v1';", MODELS_JS + "\nconst KEY='thrissur5_change_marks_v1';")
rep("const by=p=>p.rf21>=.5&&p.rf5>=.5?'both':p.rf21>=.5?'rf21':p.rf5>=.5?'rf5':'none';\nconst byTxt={both:'Both models',rf21:'RF-21 only',rf5:'RF5 only',none:'Not flagged'};",
    "const FL={s5:.7,rf21:.5,rf5:.5};\nconst by=p=>p.s5>=.7?'flag':'none';\nconst byTxt={flag:'Simple-5 flagged',none:'Simple-5 not flagged'};\n"
    "const anyF=p=>MS.some(([n,c])=>p[c]>=FL[c]);\n"
    "const chips=p=>`<span class=\"chips\">${MS.map(([n,c])=>`<span class=\"${p[c]>=FL[c]?'on':''}\">${n} <b>${p[c].toFixed(2)}</b></span>`).join('')}</span>`;")
rep('<button data-t="results">Results table</button><button data-t="claude">Claude check (not flagged)</button><button data-t="features">Features (RF5 & RF-21)</button>',
    '<button data-t="results">Results table</button><button data-t="claude">Claude check (all 178)</button><button data-t="map">Map / KML</button><button data-t="features">Models &amp; features</button>')
rep("<span>RF-21 <b>${p.rf21.toFixed(2)}</b> &nbsp; RF5 <b>${p.rf5.toFixed(2)}</b></span></div>", "${chips(p)}</div>")
rep("<span>RF-21 <b>${p.rf21.toFixed(3)}</b> &nbsp; RF5 <b>${p.rf5.toFixed(3)}</b></span></div>", "${chips(p)}</div>")
rep("(fm==='all'||(fm==='rf21'&&p.rf21>=.5)||(fm==='rf5'&&p.rf5>=.5)||(fm==='both'&&by(p)==='both')||(fm==='none'&&by(p)==='none'))",
    "(fm==='all'||(fm==='none'?!anyF(p):p[fm]>=FL[fm]))")
rep("(${PTS.filter(p=>p.v===name&&by(p)!=='none').length} flagged by a model)", "(${PTS.filter(p=>p.v===name&&p.s5>=.7).length} flagged by Simple-5 at 0.7)")
rep('Sorted by RF-21 score, highest first.', 'Sorted by Simple-5 score, highest first. A blue score = that model flags it (Simple-5 at 0.7, RF-21 and RF5 at 0.5).')
# results tables: 3 models
rep("const M=[['RF-21','rf21'],['RF5','rf5']];", "const M=MS;")
rep("const f=(c,t)=>real.filter(p=>p[c]>=t).length;\n    rc+=`<tr class=\"${n==='All'?'tot':''}\"><td>${n==='All'?'All 5 villages':n}</td><td>${m}/${ps.length}</td><td>${real.length}</td><td>${f('rf21',.5)} (${pct(f('rf21',.5),real.length)})</td><td>${f('rf21',.7)} (${pct(f('rf21',.7),real.length)})</td><td>${f('rf5',.5)} (${pct(f('rf5',.5),real.length)})</td><td>${f('rf5',.7)} (${pct(f('rf5',.7),real.length)})</td></tr>`",
    "const f=(c,t)=>real.filter(p=>p[c]>=t).length;\n    rc+=`<tr class=\"${n==='All'?'tot':''}\"><td>${n==='All'?'All 5 villages':n}</td><td>${m}/${ps.length}</td><td>${real.length}</td>`+MS.flatMap(([mn,c])=>[.5,.7].map(t=>`<td>${f(c,t)} (${pct(f(c,t),real.length)})</td>`)).join('')+`</tr>`")
rep('<th>Found by RF-21 0.5</th><th>Found by RF-21 0.7</th><th>Found by RF5 0.5</th><th>Found by RF5 0.7</th>',
    '<th>Simple-5 0.5</th><th>Simple-5 0.7</th><th>RF-21 0.5</th><th>RF-21 0.7</th><th>RF5 0.5</th><th>RF5 0.7</th>')
rep("[['RF-21','rf21'],['RF5','rf5']].forEach(([mn,c],mi)=>[.5,.7]", "MS.forEach(([mn,c],mi)=>[.5,.7]", 2)
rep("Flags 0.7 is the stricter list (score 0.7 or more).", "Flags 0.7 is the stricter list (score 0.7 or more). <b>Simple-5 is meant to be used at 0.7</b>; RF-21 and RF5 at 0.5.")
# Claude page: all 178 checked
rep("const NF=PTS.filter(p=>by(p)==='none'), names=[...VIL.map(v=>v.name),'All'];", "const NF=PTS.filter(p=>p.s5<.7), names=[...VIL.map(v=>v.name),'All'];")
rep("rc+=`<tr class=\"${n==='All'?'tot':''}\"><td>${n==='All'?'All 5 villages':n}</td><td><b>${ps.length}</b></td>`+[['rf21',.5],['rf21',.7],['rf5',.5],['rf5',.7]]",
    "rc+=`<tr class=\"${n==='All'?'tot':''}\"><td>${n==='All'?'All 5 villages':n}</td><td><b>${ps.length}</b></td>`+[['s5',.5],['s5',.7],['rf21',.5],['rf21',.7],['rf5',.5],['rf5',.7]]")
rep('<th colspan=2>RF-21 0.5</th><th colspan=2>RF-21 0.7</th><th colspan=2>RF5 0.5</th><th colspan=2>RF5 0.7</th></tr>\n  <tr><th>Found</th><th>Missed</th><th>Found</th><th>Missed</th><th>Found</th><th>Missed</th><th>Found</th><th>Missed</th></tr>',
    '<th colspan=2>Simple-5 0.5</th><th colspan=2>Simple-5 0.7</th><th colspan=2>RF-21 0.5</th><th colspan=2>RF-21 0.7</th><th colspan=2>RF5 0.5</th><th colspan=2>RF5 0.7</th></tr>\n  <tr>' + '<th>Found</th><th>Missed</th>' * 6 + '</tr>')
rep("<h2>Claude check: the patches NO model flagged</h2>", "<h2>Claude check: every one of the 178 patches</h2>")
rep("Claude looked at the Wayback before/after photo of <b>every one of the ${NF.length} patches</b> that neither RF-21 nor RF5 flagged (score below 0.5 for both), plus all flagged patches.",
    "Claude looked at the Wayback before/after photo of <b>all ${PTS.length} candidate patches</b> (flagged or not). The first table counts the ${NF.length} patches Simple-5 did NOT flag at 0.7.")
rep("<th>Not flagged by either model</th>", "<th>Not flagged by Simple-5 (0.7)</th>")
rep("(Claude labels, all 840)", "(Claude labels, all 178)", 2)
rep("Counted over all 840 candidates minus Claude's UNSURE ones.", "Counted over all 178 candidates minus Claude's UNSURE ones.")
rep("<h2>Real changes that NO model flagged (${miss.length})</h2>", "<h2>Real changes Simple-5 missed at 0.7 – the FN (${miss.length})</h2>")
rep("const vf=document.getElementById('cv')?.value||'All', miss=NF.filter(p=>CK(p.claude)==='REAL'&&(vf==='All'||p.v===vf));",
    "const vf=document.getElementById('cv')?.value||'All', miss=NF.filter(p=>CK(p.claude)==='REAL'&&(vf==='All'||p.v===vf)).sort((a,b)=>b.s5-a.s5);")
# card colour on Claude page follows the label
rep('<div class="card m-${p.claude===\'NEW\'?\'NEW\':\'CLEARED\'}" data-id="${p.id}">', '<div class="card m-NEW" data-id="${p.id}">')
# help text
rep("Each card is one candidate patch (all 840, flagged or not). The tag shows which model flagged it. Left photo = before (Esri Wayback, ~Feb 2025), right photo = after (~Apr/May 2026).",
    "Each card is one candidate patch (all 178, flagged or not). The green tag = Simple-5 flags it at 0.7; blue score chips = which models flag it. Left photo = before (Esri Wayback, 3 Feb 2025), right photo = after (5 May 2026).")
rep("<div class=\"note\">Scores: RF-21 = new model (21 features, trained on 15 villages). RF5 = current model (5 features, trained on Test 1). A patch is flagged when its score is 0.5 or more.</div>",
    "<div class=\"note\">Scores: Simple-5 = the new simple model (logistic formula on 5 satellite features, flag at 0.7). RF-21 = random forest on 21 features (flag at 0.5). RF5 = earlier model (flag at 0.5). None of these 5 villages was used to train any model.</div>")
# export
rep("const rows=['id,village,lat,lon,px,rf21_score,rf5_score,flagged_by,my_label,real'].concat(PTS.map(p=>[p.id,p.v,p.lat,p.lon,p.px,p.rf21,p.rf5,byTxt[by(p)],marks[p.id]||'',",
    "const rows=['id,village,lat,lon,px,simple5_score,rf21_score,rf5_score,simple5_flag_07,my_label,real'].concat(PTS.map(p=>[p.id,p.v,p.lat,p.lon,p.px,p.s5,p.rf21,p.rf5,p.s5>=.7?1:0,marks[p.id]||'',")
rep("a.download='my_marks_hilly.csv'", "a.download='my_marks_thrissur5.csv'")
# features page: Simple-5 first
rep("function features(){return `<h2>Model features: RF5 (5) and RF-21 (21)</h2>",
    "function features(){return `<h2>Simple-5: the main model on this page</h2>\n  <div class=\"help\">A single formula, no random forest. It can run inside Google Earth Engine for every village in Kerala.<br><code>/*FORMULA*/</code></div>\n"
    "  <table><tr><th>Feature</th><th>Source</th><th>What it measures</th><th>Effect</th></tr>\n"
    "  <tr><td><b>d_bright</b></td><td>Sentinel-2</td><td>Change in visible brightness (after − before)</td><td>Brighter = more likely change (new roof, bare soil)</td></tr>\n"
    "  <tr><td><b>bsi1</b></td><td>Sentinel-2</td><td>Bare-soil index AFTER</td><td>More bare soil = more likely</td></tr>\n"
    "  <tr><td><b>ndvi1</b></td><td>Sentinel-2</td><td>Greenness (NDVI) AFTER</td><td>Still very green = less likely</td></tr>\n"
    "  <tr><td><b>drise</b></td><td>Dynamic World</td><td>Rise in built-up probability, minus the village-wide drift</td><td>Bigger rise = more likely</td></tr>\n"
    "  <tr><td><b>base</b></td><td>Dynamic World</td><td>Built-up probability BEFORE</td><td>Already built-up = less likely to be new</td></tr></table>\n"
    "  <div class=\"note\">Trained on 680 labels from 15 other villages (Tests 1–3). Not trained on any of these 5 villages. Flag at 0.7 (strict) or 0.5 (catch more, more false alarms).</div>\n"
    "  <h2>Older models for comparison: RF5 (5) and RF-21 (21)</h2>")
rep("RF-21: Random Forest, 500 trees, min 3 samples per leaf, sqrt features per split, balanced class weight, 5 seeds averaged; missing values filled with the median. Trained on 680 labels from 15 villages (none of the 5 hilly villages).",
    "RF-21: Random Forest, 500 trees, min 3 samples per leaf, sqrt features per split, balanced class weight, 5 seeds averaged; missing values filled with the median. Trained on 680 labels from 15 villages (none of these 5 villages).")
rep("That is why most missed changes (Puthoor) look like \"no change\" to both models.", "That is why most missed changes look like \"no change\" to every model.")
# map tab
rep("m.innerHTML=tab==='results'?results():tab==='claude'?claudePage():", "m.innerHTML=tab==='results'?results():tab==='claude'?claudePage():tab==='map'?mapPage():")
MAP = r'''
function mapPage(){
  const L=[['TP','#00c800','flagged and real change (correct catch)'],['FP','#ff0000','flagged but no real change (false alarm)'],['FN','#ffa500','real change the model missed'],['TN','#b4b4b4','no change and not flagged (correct)'],['UNSURE','#ff00ff','photo not clear enough to decide']];
  return `<h2>Map: results in Google Earth (KML)</h2>
  <div class="help">Open a KML file in <b>Google Earth Pro</b> (File → Open) or drag it into <b>earth.google.com</b>. Each patch is coloured by its result, using Claude's check of the before/after photos. White lines = the 5 village boundaries. Click a patch to see its scores and links to the Wayback photos.</div>
  <div class="legend" style="line-height:2">${L.map(([k,c,t])=>`<div><span style="background:${c}"></span><b>${k}</b> = ${t}</div>`).join('')}</div>
  <h2>KML files</h2><table><tr><th>File</th><th>Model and threshold</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Unsure</th></tr>
  ${KML.map(k=>`<tr class="${k.main?'r21':''}"><td><a href="kml/${k.file}" download>${k.file}</a>${k.main?' <b>(main)</b>':''}</td><td>${k.name} ≥ ${k.thr}</td><td>${k.TP}</td><td>${k.FP}</td><td>${k.FN}</td><td>${k.TN}</td><td>${k.UNSURE}</td></tr>`).join('')}</table>
  <div class="note">The same KML files are in the <b>kml</b> folder next to this page.</div>`}
'''
rep("function render(){", MAP + "function render(){")
t = t.replace('/*DATA*/', '/*DATA*/')
open(os.path.join(H, 'thr5_template.html'), 'w', encoding='utf8').write(t); print('ok')
