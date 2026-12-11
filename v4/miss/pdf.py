from load import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as ap
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RI
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
d=load(); B=['open','light green','green','dense green']
d['band']=pd.cut(d.ndvi1,[-1,.45,.55,.65,1],labels=B)
def tab(s,t):
    f=d[s]>=t; r=[]
    for b in B:
        x=d[d.band==b]; fx=f[x.index]; tp=((x.y==1)&fx).sum(); fp=((x.y==0)&fx).sum(); real=x.y.sum()
        r.append(dict(band=b,n=len(x),real=real,TP=tp,FP=fp,FN=real-tp,recall=tp/real,prec=tp/max(tp+fp,1),ap=ap(x.y,x[s])))
    return pd.DataFrame(r)
A=tab('rf5',.35); C=tab('comb',.40)
# chart 1
fig,ax=plt.subplots(figsize=(7,3.4)); xs=np.arange(4)
ax.bar(xs-.2,A.recall*100,.4,label='RF5 (0.35), sent to lead',color='#6b8fb5')
ax.bar(xs+.2,C.recall*100,.4,label='RF5 + time-series (0.40), test',color='#d08a3c')
for i in range(4):
    ax.text(i-.2,A.recall[i]*100+1.5,f'{A.recall[i]*100:.0f}%',ha='center',fontsize=8)
    ax.text(i+.2,C.recall[i]*100+1.5,f'{C.recall[i]*100:.0f}%',ha='center',fontsize=8)
ax.set_xticks(xs,[f'{b}\n({A.real[i]} real changes)' for i,b in enumerate(B)],fontsize=8)
ax.set_ylabel('Share of real changes found'); ax.set_ylim(0,100); ax.legend(fontsize=8,frameon=False)
ax.spines[['top','right']].set_visible(False); ax.set_title('Real changes found, by tree cover before the change',fontsize=10)
plt.tight_layout(); plt.savefig('c1.png',dpi=200); plt.close()
# chart 2: where the misses are
fig,ax=plt.subplots(figsize=(7,2.4))
ax.barh([0],[A.FN[0]],color='#9fc5a8'); l=A.FN[0]
cols=['#9fc5a8','#6fa77d','#3f7f50','#1f4f2c']
for i in range(4):
    ax.barh([0],[A.FN[i]],left=sum(A.FN[:i]),color=cols[i]); ax.text(sum(A.FN[:i])+A.FN[i]/2,0,f'{B[i]}\n{A.FN[i]}',ha='center',va='center',fontsize=8,color='white' if i>1 else 'black')
ax.set_yticks([]); ax.set_xlim(0,A.FN.sum()); ax.set_xlabel('Missed real changes (FN), RF5 at 0.35, total 135'); ax.spines[['top','right','left']].set_visible(False)
plt.tight_layout(); plt.savefig('c2.png',dpi=200); plt.close()

ss=getSampleStyleSheet(); H1=ParagraphStyle('h1',parent=ss['Heading1'],fontSize=16,spaceAfter=6); H2=ParagraphStyle('h2',parent=ss['Heading2'],fontSize=12.5,spaceBefore=8,spaceAfter=4)
P=ParagraphStyle('p',parent=ss['BodyText'],fontSize=10,leading=14); S=ParagraphStyle('s',parent=P,fontSize=8.5,leading=11,textColor=colors.HexColor('#555555'))
def T(rows,w=None):
    t=Table(rows,colWidths=w,hAlign='LEFT'); t.setStyle(TableStyle([('FONT',(0,0),(-1,-1),'Helvetica',8.8),('FONT',(0,0),(-1,0),'Helvetica-Bold',8.8),
      ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eef5')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#bbbbbb')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)])); return t
pc=lambda v:f'{v*100:.0f}%'
E=[]
E+= [Paragraph('Why the model misses new buildings in hilly villages',H1),
 Paragraph('Hilly 5 villages: Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode. 839 patches counted (Claude photo labels plus your 66 unsure decisions), 226 real changes. 9 Dec 2026.',S),Spacer(1,6),
 Paragraph('Main finding',H2),
 Paragraph('The model does not fail because of slope or patch size. It fails because of <b>tree cover</b>. Where the land was open before the change, RF5 finds <b>80%</b> of real changes. Where it was under dense trees, it finds only <b>8%</b>. '
  f'Of the 135 changes RF5 missed, <b>{A.FN[2]+A.FN[3]} ({(A.FN[2]+A.FN[3])/135*100:.0f}%)</b> were under green or dense green cover.',P),Spacer(1,4),
 RI('c1.png',width=170*mm,height=82*mm),
 Paragraph('Tree cover is measured with Sentinel-2 NDVI before the change (ndvi1). Open: up to 0.45. Light green: 0.45 to 0.55. Green: 0.55 to 0.65. Dense green: above 0.65.',S),
 RI('c2.png',width=170*mm,height=58*mm)]
E+=[PageBreak(),Paragraph('1. Numbers by tree cover',H2),
 T([['Tree cover','Patches','Real','RF5 TP','RF5 FP','RF5 FN','RF5\nrecall','RF5\nprecision','RF5+TS\nrecall','RF5+TS\nprecision']]+
   [[r.band,r.n,r.real,r.TP,r.FP,r.FN,pc(r.recall),pc(r.prec),pc(C.recall[i]),pc(C.prec[i])] for i,r in A.iterrows()],w=[24*mm,16*mm,13*mm,15*mm,15*mm,15*mm,15*mm,18*mm,18*mm,20*mm]),
 Paragraph('RF5 is at threshold 0.35. RF5+TS = (RF5 + ExtraTrees on monthly time-series) / 2 at threshold 0.40.',S),
 Paragraph('2. Why tree cover hides the change',H2),
 Paragraph('A new house built inside a coconut or rubber garden is small, and the trees around it often stay. A Sentinel-2 pixel is 10 m x 10 m, so the roof covers only part of a pixel and the trees still dominate it. '
  'The table below shows the median value of the main signals. The missed changes (FN) look almost the same as patches with no change (TN). The changes the model found (TP) look very different.',P),Spacer(1,3)]
g=np.select([(d.y==1)&(d.rf5>=.35),(d.y==1)&(d.rf5<.35),(d.y==0)&(d.rf5>=.35)],['TP','FN','FP'],'TN'); d['g']=g
m=d.groupby('g')[['ndvi1','d_bright','d_ndvi','d_vv','ts_ndvi_drop']].median()
lab={'ndvi1':'Tree cover before (NDVI)','d_bright':'Brightness change (S2)','d_ndvi':'Greenness change (S2)','d_vv':'Radar change (S1 VV, dB)','ts_ndvi_drop':'Biggest monthly greenness drop'}
E+=[T([['Signal (median)','Found (TP)','Missed (FN)','No change (TN)']]+[[lab[k],f'{m.loc["TP",k]:.3f}',f'{m.loc["FN",k]:.3f}',f'{m.loc["TN",k]:.3f}'] for k in lab]),
 Paragraph('Example: brightness change is 0.023 for found changes but 0.006 for missed ones, almost the same as 0.005 for no change. With this data the model cannot separate them.',S)]
def seg(col,bins,labels):
    f=d.rf5>=.35; d['b']=pd.cut(d[col],bins,labels=labels); r=[]
    for b in labels:
        x=d[d.b==b]; tp=((x.y==1)&f[x.index]).sum(); fp=((x.y==0)&f[x.index]).sum(); r.append([b,len(x),x.y.sum(),pc(tp/x.y.sum()),pc(tp/max(tp+fp,1))])
    return r
E+=[Paragraph('3. What is not the problem',H2),
 Paragraph('Steep slope and small patches were suspected. The data says no. The steepest patches have the best recall.',P),Spacer(1,3),
 T([['Slope','Patches','Real','Recall','Precision']]+seg('slope',[0,3,6,10,90],['0-3 deg','3-6 deg','6-10 deg','over 10 deg']),w=[30*mm,20*mm,18*mm,20*mm,22*mm]),Spacer(1,4),
 T([['Patch size','Patches','Real','Recall','Precision']]+seg('px',[0,10,20,40,1e4],['up to 10 px','11-20 px','21-40 px','over 40 px']),w=[30*mm,20*mm,18*mm,20*mm,22*mm]),
 Paragraph('1 px = 10 m x 10 m = 100 m2.',S),
 Paragraph('4. New buildings are harder than clearings',H2),
 Paragraph('RF5 at 0.35 finds 47 of 139 new buildings (34%) but 44 of 87 cleared plots (51%). Of the 139 new buildings, 86 were in green or dense green cover. Cleared bare land is bright and easy to see. A roof under trees is not.',P)]
E+=[PageBreak(),Paragraph('5. A fix we tried that did not work',H2),
 Paragraph('Idea: use a lower threshold only in green areas, so the model flags more there. To test it fairly, the two thresholds were chosen on 4 villages and then applied to the 5th, for each village in turn.',P),Spacer(1,3)]
from green import out as _o
E+=[T([['Score','Rule','TP','FP','FN','Precision','Recall']]+[[('RF5' if o[0]=='rf5' else 'RF5+TS'),o[1],o[2],o[3],o[4],pc(o[6]),pc(o[7])] for o in _o if 'LOVO' in o[1]]),
 Paragraph('Result: no real gain. For RF5 it found 10 more changes but also added 13 false alarms. For RF5+TS it was slightly worse. Lowering the threshold only helps if the signal is there. Under trees the signal is too weak.',P),
 Paragraph('6. What did help: monthly time-series',H2),
 Paragraph('Adding monthly Sentinel-1 and Sentinel-2 data helps the most where the data is weakest. Average precision (AP, ranking quality, 1.0 = perfect) by tree cover:',P),Spacer(1,3),
 T([['Tree cover','Real share','AP RF5','AP RF5+TS']]+[[b,pc(A.real[i]/A.n[i]),f'{A.ap[i]:.2f}',f'{C.ap[i]:.2f}'] for i,b in enumerate(B)],w=[30*mm,22*mm,22*mm,25*mm]),
 Paragraph('In dense green the AP rises from 0.23 to 0.40. The monthly data can catch the month when trees were cut for a house, even when the yearly difference misses it. In dense green, recall went from 2 of 25 to 5 of 25, with 1 false alarm.',P),
 Paragraph('7. Suggestions to make the model better',H2),
 Paragraph('<b>a. Report a tree-cover tag with each result.</b> Flags in open and light green areas can be trusted (precision about 70-80%). In green areas the model misses most changes, so a "no flag" there does not mean "no change". This tells users where the model is blind.',P),
 Paragraph('<b>b. Move to RF5 + time-series</b> after testing it on 3-4 new hilly villages. It gives the biggest gain in green areas.',P),
 Paragraph('<b>c. Higher-resolution images for green areas only.</b> 10 m data is the limit under canopy. Planet NICFI (about 4.7 m, monthly) or Open Buildings Temporal could be used only for the green patches, which keeps the cost low.',P),
 Paragraph('<b>d. Do not spend more time on new algorithms.</b> Earlier tests of 108 model and feature combinations, and today\'s threshold test, all hit the same limit. The next gain must come from better data.',P)]
E+=[PageBreak(),Paragraph('Work summary',H2),
 Paragraph('<b>Yesterday (8 Dec 2026)</b>',P),
 Paragraph('- Tested 5 connected Thrissur villages and found a training leak (Pilakkad was in both training and test). Fixed it and re-tested.<br/>'
  '- Retrained RF5 on more villages and tested a 6-feature logistic model on the hilly 5. Neither beat the deployed RF5 at threshold 0.35.<br/>'
  '- Reviewed 67 unsure patches with live Wayback photos. 66 decided. Final labels: 839 patches.<br/>'
  '- Re-ran the benchmark (12 models x 9 feature sets) with the final labels. No model was clearly better than RF5.<br/>'
  '- Built monthly time-series features (Oct 2024 to May 2026, Sentinel-1 and Sentinel-2). RF5 + time-series raised AP from 0.57 to 0.64 and recall from 40% to 49% at the same precision.<br/>'
  '- Results for the 5 villages at RF5 0.35: TP 91, FP 43, FN 135, TN 570 (precision 68%, recall 40%, accuracy 79%).',P),Spacer(1,6),
 Paragraph('<b>Today (9 Dec 2026)</b>',P),
 Paragraph('- Studied the 135 missed changes to find out why the model misses them.<br/>'
  '- Found that tree cover is the main reason: recall is 80% in open land and 8% under dense trees. 76% of misses are in green areas.<br/>'
  '- Showed that slope and patch size are not the reason.<br/>'
  '- Tested a tree-cover-based threshold with a fair leave-one-village-out check. It gave no real gain.<br/>'
  '- Showed that the time-series model helps most in green areas (AP 0.23 to 0.40 in dense green).<br/>'
  '- Wrote suggestions: a tree-cover tag in results, time-series model, and higher-resolution data for green areas.',P)]
SimpleDocTemplate('C:/Users/Sneha/Desktop/Hilly_Misses_Tree_Cover.pdf',pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,topMargin=16*mm,bottomMargin=16*mm,title='Why the model misses new buildings in hilly villages').build(E)
print('ok')
