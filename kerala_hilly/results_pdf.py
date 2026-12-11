import pandas as pd, subprocess
S=pd.read_csv('outputs/scores_v3.csv'); H=pd.read_csv('hilly_list.csv',dtype={'village_code':str})
S['code']=S.village.str[-6:]
lp=pd.read_csv('lab/latest_photo.csv').set_index('village').latest_photo
V=S.groupby(['code','village']).agg(patches=('id','size'),flagged=('flag','sum'),flag_ha=('ha',lambda s:s[S.loc[s.index,'flag']==1].sum()),hi=('score',lambda s:(s>=.6).sum())).reset_index()
V=H.rename(columns={'village_code':'code'}).merge(V,on='code',how='left').fillna({'patches':0,'flagged':0,'flag_ha':0,'hi':0})
V['photo']=V.village.map(lp).fillna('-'); V['pct']=(100*V.flagged/V.patches.replace(0,1)).round(0)
V=V.sort_values(['district','village_name']); V.to_csv('outputs/village_results.csv',index=False)
D=V.groupby('district').agg(villages=('code','size'),km2=('area_km2','sum'),patches=('patches','sum'),flagged=('flagged','sum'),flag_ha=('flag_ha','sum')).reset_index()
D['pct']=(100*D.flagged/D.patches).round(0)
def tr(cells,cls=''): return f'<tr class="{cls}">'+''.join(f'<td>{c}</td>' for c in cells)+'</tr>'
rows=''.join(tr([r.district,r.taluk,r.village_name if isinstance(r.village_name,str) else '(census town)',r.code,f'{r.area_km2:.0f}',f'{r.median_slope_deg:.1f}',int(r.patches),int(r.flagged),f'{r.pct:.0f}%',f'{r.flag_ha:.1f}',int(r.hi),r.photo],'ok' if r.photo>='2025-12' else '') for r in V.itertuples())
drows=''.join(tr([r.district,r.villages,f'{r.km2:,.0f}',f'{r.patches:,}',f'{r.flagged:,}',f'{r.pct:.0f}%',f'{r.flag_ha:,.0f}']) for r in D.sort_values('flag_ha',ascending=False).itertuples())
drows+=tr(['<b>Total</b>',V.shape[0],f'{V.area_km2.sum():,.0f}',f'{int(V.patches.sum()):,}',f'{int(V.flagged.sum()):,}',f'{100*V.flagged.sum()/V.patches.sum():.0f}%',f'{V.flag_ha.sum():,.0f}'],'tot')
E9=''.join(tr([r.village,r.TP,r.FP,r.FN,r.TN,f"{r.P}%",f"{r.R}%",f"{r.Acc}%"],'tot' if r.village=='TOTAL' else '') for r in pd.read_csv('lab/eval9.csv').itertuples())
C9=''.join(tr([f"{r.thr:.2f}",r.TP,r.FP,r.FN,f"{r.P}%",f"{r.R}%"],'tot' if abs(r.thr-.41)<1e-6 else '') for r in pd.read_csv('lab/curve9.csv').itertuples())
html=f'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>@page{{size:A4;margin:12mm}}body{{font-family:Segoe UI,Arial;font-size:9.5pt;color:#1d2433}}h1{{color:#12357a;font-size:18pt;margin:0}}h2{{color:#12357a;font-size:13pt;border-bottom:2px solid #12357a;margin:16px 0 6px}}
table{{border-collapse:collapse;width:100%;font-size:8.5pt}}td,th{{border:1px solid #c9d2e3;padding:3px 5px}}th{{background:#e3eaf7}}tr.tot td{{font-weight:700;background:#f3f6fb}}tr.ok td{{background:#e8f6ec}}.box{{border:1px solid #f0c36d;background:#fff8e6;padding:7px 10px;border-radius:6px;margin:6px 0}}</style></head><body>
<h1>Ensemble v3 on 232 hilly villages of Kerala: results so far</h1><div>11 Dec 2026 · change Nov 2024–Mar 2025 vs Nov 2025–Mar 2026 · threshold 0.41</div>
<h2>1. Summary</h2><ul><li>232 villages (median slope ≥ 10°), 16,259 km², 13 districts. Kanthalloor had no candidate patch.</li>
<li><b>{int(V.patches.sum()):,}</b> candidate patches; <b>{int(V.flagged.sum()):,}</b> flagged as new change ({100*V.flagged.sum()/V.patches.sum():.0f}%), <b>{V.flag_ha.sum():,.0f} ha</b>.</li>
<li>{int(V.hi.sum()):,} flags have a high score (≥ 0.6) and are the most certain.</li></ul>
<div class="box"><b>Accuracy for these villages is not known yet.</b> No patch here has been checked on photos. Only 9 villages have a Wayback photo from Dec 2025 or later (green rows below); for the others the newest photo is from 2025 or earlier, so a 2026 change cannot be checked there. The 9 villages (1,101 patches) are being labelled now; their TP/TN/FP/FN will be added. Until then, the expected accuracy comes from the test villages in section 3.</div>
<h2>2. District summary</h2><table><tr><th>District</th><th>Villages</th><th>km²</th><th>Patches</th><th>Flagged</th><th>% flagged</th><th>Flagged ha</th></tr>{drows}</table>
<h2>3. Tested accuracy (villages never used in training, labelled on photos)</h2>
<table><tr><th>Fresh 5 village</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th></tr>
{tr(['Neyyattinkara-628542',14,4,10,86,'78%','58%'])}{tr(['Thalassery-627287',20,2,10,74,'91%','67%'])}{tr(['Talappilly-627759',4,3,2,37,'57%','67%'])}{tr(['Talappilly-627764',4,4,0,14,'50%','100%'])}{tr(['Talappilly-627770',1,1,0,9,'50%','100%'])}{tr(['Total',43,14,22,220,'75%','66%'],'tot')}</table>
<table style="margin-top:6px"><tr><th>Best 5 village</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th></tr>
{tr(['Ernad-627466',20,8,28,167,'71%','42%'])}{tr(['Kozhikode-627426',34,11,45,153,'76%','43%'])}{tr(['Neyyattinkara-628539',23,23,25,234,'50%','48%'])}{tr(['Taliparamba-627213',8,25,8,86,'24%','50%'])}{tr(['Thalassery-627273',26,16,16,114,'62%','62%'])}{tr(['Total',111,83,122,754,'57%','48%'],'tot')}</table>
<h2>3b. Hilly test: 9 hilly villages with 2026 photos (all 1,101 candidate patches labelled)</h2>
<p>Only these 9 of the 232 villages have a Wayback photo from Dec 2025 or later, so only here can 2026 change be checked. Every candidate patch (flagged and not flagged) was labelled: New/extension or Cleared = change; no change = not change. Patches with the same photo before and after, cloud or a blurry before-photo were left out (83).</p>
<table><tr><th>Village</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th><th>Accuracy</th></tr>{E9}</table>
<p style="margin-top:6px"><b>Threshold choice on these 9 villages</b></p>
<table><tr><th>Threshold</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr>{C9}</table>
<p><b>What this shows:</b> the model finds 82% of land clearing but only 44% of new buildings. Most missed changes are single small houses under tree cover, which 10 m satellite pixels cannot see. Most false alarms are plantation replanting, tree felling and seasonal bare soil on slopes. Lowering the threshold adds about 4 false alarms for every extra true change, so 0.41 is kept; patches scoring 0.30 to 0.41 are best checked by eye as a second list.</p>
<p>Note: the hilly set flags 34% of candidates against about 18% in the test villages. Its patches show stronger loss of greenery and more bare soil, which suggests many flags are land clearing (plantation replanting, tree felling, landslides) rather than buildings. The labelling of the 9 villages will show this.</p>
<h2>4. Every village</h2><p>Patches = candidates; Flagged = score ≥ 0.41; High = score ≥ 0.6; Photo = date of newest Wayback photo at the village centre (green = can be checked for 2026).</p>
<table><tr><th>District</th><th>Taluk</th><th>Village</th><th>Code</th><th>km²</th><th>Slope°</th><th>Patches</th><th>Flagged</th><th>%</th><th>Flag ha</th><th>High</th><th>Photo</th></tr>{rows}</table></body></html>'''
open('outputs/results.html','w',encoding='utf-8').write(html)
E=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
subprocess.run([E,'--headless=new','--disable-gpu','--user-data-dir=C:/Users/Sneha/.claude/jobs/73317618/tmp/edgeprof','--no-pdf-header-footer','--print-to-pdf=C:/Users/Sneha/OneDrive/Desktop/Hilly232_Results_v3.pdf','file:///C:/Users/Sneha/Downloads/wayanad_final/kerala_hilly/outputs/results.html'],capture_output=True)
print('ok',int(V.hi.sum()))
