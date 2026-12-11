import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
T='C:/Users/Sneha/AppData/Local/Temp/'
def tpfp(fn,title,rows):
    fig,ax=plt.subplots(figsize=(7,3.2),dpi=150);x=range(len(rows));w=.38
    ax.bar([i-w/2 for i in x],[r[1] for r in rows],w,color='#2f7d55',label='TP (real changes found)')
    ax.bar([i+w/2 for i in x],[r[2] for r in rows],w,color='#b4441f',label='FP (false alarms)')
    for i,r in enumerate(rows): ax.text(i-w/2,r[1]+1,r[1],ha='center',fontsize=10);ax.text(i+w/2,r[2]+1,r[2],ha='center',fontsize=10)
    ax.set_xticks(list(x));ax.set_xticklabels([r[0] for r in rows],fontsize=9);ax.set_title(title,fontsize=11);ax.legend(fontsize=8,frameon=False)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    fig.tight_layout();fig.savefig(T+fn);plt.close(fig)
tpfp('m1.png','Hilly 5 (839 patches): adding TP without adding FP',[('RF5 0.35',91,43),('RF5+TS mean 0.35\n(yesterday)',132,77),('New: geo-mean 0.39',104,42)])
tpfp('m2.png','5 NEW hilly villages, no retraining (386 patches)',[('RF5 0.35',63,67),('New: geo-mean 0.39',64,46)])
S=getSampleStyleSheet();H=S['Title'];H2=S['Heading2'];B=S['BodyText'];B.fontSize=11;B.leading=15
def tab(d,hi=None):
    t=Table(d,hAlign='LEFT');st=[('GRID',(0,0),(-1,-1),.4,colors.grey),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#0f3b2e')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTSIZE',(0,0),(-1,-1),10),('ALIGN',(1,0),(-1,-1),'RIGHT')]
    if hi: st.append(('BACKGROUND',(0,hi),(-1,hi),colors.HexColor('#fff1b3')))
    t.setStyle(TableStyle(st));return t
E=[Paragraph('Hilly villages: adding real changes without adding false positives',H),Paragraph('Update, 10 Dec 2026. Villages: Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode (+ 5 new hilly villages for a blind test).',B),Spacer(1,8),
Paragraph('1. The fix: geometric mean of the two models',H2),
Paragraph('Yesterday, RF5 + time-series (average) at 0.35 added 41 real changes but also 34 false positives. New method: <b>score = sqrt(RF5 x time-series)</b>, flag at 0.39. A patch is flagged only when both models agree.',B),
Image(T+'m1.png',width=480,height=220),
tab([['Hilly 5, 839 patches','TP','FP','FN','TN','Precision','Recall'],['RF5, 0.35','91','43','135','570','68%','40%'],['RF5 + TS mean, 0.35 (yesterday)','132','77','94','536','63%','58%'],['Geo-mean, 0.39 (new)','104','42','122','571','71%','46%']],3),
Spacer(1,6),Paragraph('Fair test (threshold for each village chosen on the other 4): +13 TP, FP unchanged (bootstrap: TP +4 to +22, FP -9 to +9).',B),
PageBreak(),Paragraph('2. Label check of misses and false positives',H2),
Paragraph('All 164 misses and false positives were re-checked by eye. 49 of 122 misses were not real changes (18 repainted roofs, 10 built outside the patch, 21 no change). 13 of 42 false positives were real changes.',B),
tab([['Hilly 5, corrected labels','TP','FP','FN','TN','Precision','Recall'],['RF5, 0.35','100','34','92','613','75%','52%'],['Geo-mean, 0.39','117','29','75','618','80%','61%']],2),
Paragraph('The 0.39 threshold was chosen on these villages, so 80% is optimistic. The blind test below is the honest figure.',B),
Paragraph('3. Blind test: 5 new hilly villages, model not retrained',H2),
Paragraph('Vattamkulam, Puthuruthy, Keecherry, Thayyur, Vizhinjam (Part). 412 candidate patches, 386 counted, 90 real changes.',B),
Image(T+'m2.png',width=440,height=200),
tab([['New 5 villages','TP','FP','FN','TN','Precision','Recall'],['RF5, 0.35','63','67','27','229','48%','70%'],['Geo-mean, 0.39','64','46','26','250','58%','71%']],2),
Paragraph('Same real changes, 21 fewer false positives. Labels for these 5 villages are not yet verified; Thayyur and Puthuruthy photos are hazy.',B),
PageBreak(),Paragraph('4. Why real changes are still missed',H2),
Paragraph('Most misses are small houses under tree cover. At 10 m resolution the roof is not visible.',B),
Image('miss/c1.png',width=480,height=235),
Paragraph('Tried without gain: 160+ model and feature combinations, CNNs on photo chips, CCDC-style harmonic baseline, NASA OPERA disturbance, context features, patch-size filter.',B),
Paragraph('5. Next steps',H2),
Paragraph('1. KML files with the geo-mean method for the hilly villages. 2. Verify the new-village labels and retrain the time-series part on all labelled villages, then test on fresh villages. 3. High-resolution imagery only for tree-covered patches.',B),
Paragraph('Examples from the new villages (top: before Feb 2025, bottom: after Apr-May 2026)',H2),
Image('C:/Users/Sneha/OneDrive/Desktop/Kerala_Builtup_Website/img/ex_tp.jpg',width=480,height=239)]
SimpleDocTemplate('C:/Users/Sneha/OneDrive/Desktop/Hilly_Update_Meeting_10Dec.pdf',pagesize=A4,topMargin=36,bottomMargin=36,leftMargin=44,rightMargin=44).build(E);print('ok')
