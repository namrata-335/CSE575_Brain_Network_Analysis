"""Figure 2: team model balanced accuracy, chance benchmark, separate published reference."""
from pathlib import Path
from zipfile import ZipFile
import io
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path('/mnt/data')
ZIP=ROOT/'CSE575_Brain_Network_Analysis-main.zip'
OUT=ROOT/'brain_visualization_preview'/'model_performance.png'
with ZipFile(ZIP) as z:
    metrics=pd.read_csv(io.BytesIO(z.read('CSE575_Brain_Network_Analysis-main/results/metrics.csv')))
chosen=[('all','svm_kbest','SVM + feature selection'),('all','l1_logreg','L1 logistic regression'),('all','svm_nosel','SVM (all features)'),('ebc_only','svm_nosel','SVM (edge betweenness only)')]
rows=[metrics[(metrics.feature_set==f)&(metrics.model==m)].iloc[0] for f,m,_ in chosen]
vals=[r.bal_acc_mean*100 for r in rows]
fig,ax=plt.subplots(figsize=(12.8,7.1),dpi=170)
# Chance on top, model results in the middle, published result separated below.
chance_y=0
model_y=[1.35,2.35,3.35,4.35]
ref_y=6.05
ax.barh(chance_y,50,height=.62,color='#A5ADB7',edgecolor='#687380',hatch='//',zorder=3)
ax.text(52.1,chance_y,'50.0%',va='center',fontsize=11,fontweight='bold',color='#243344')
colors=['#7F8DB0','#6689B1','#497EAD','#D88DAD']
ax.barh(model_y,vals,height=.62,color=colors,zorder=3)
for y,v in zip(model_y,vals):
    ax.text(v+2.2,y,f'{v:.1f}%',va='center',fontsize=11,fontweight='bold',color='#243344')
# Original study is in the same axis for easy comparison, with clear separation.
ax.axhline(5.28,color='#9BA6B3',lw=1.2,linestyle=(0,(3,4)),zorder=1)
ax.barh(ref_y,93,height=.62,color='#B5A0BD',edgecolor='#765D81',zorder=3)
ax.text(90.4,ref_y,'~93%',ha='right',va='center',fontsize=11,fontweight='bold',color='#243344')
ax.set_yticks([chance_y]+model_y+[ref_y],['Random guessing (chance)']+[n for _,_,n in chosen]+['Published study (2012)'],fontsize=11)
ax.invert_yaxis()
ax.set_ylim(6.72,-.75)
ax.set_xlim(0,100)
ax.set_xticks([0,20,40,60,80,100])
ax.set_xlabel('Accuracy (%)',fontsize=11)
ax.grid(axis='x',alpha=.16,zorder=0)
# Dotted vertical 50% reference through the chart.
ax.axvline(50,color='#5B6573',linestyle=(0,(3,4)),lw=1.6,zorder=2)
ax.text(50.7,5.02,'50% chance baseline',fontsize=9,color='#5B6573',va='center')
ax.spines[['top','right','left']].set_visible(False)
ax.tick_params(axis='y',length=0)
ax.set_title('Predicting sex from structural brain connectivity',loc='left',fontsize=17,fontweight='bold',pad=30)
ax.text(0,1.035,'Our models: mean balanced accuracy across repeated cross-validation',transform=ax.transAxes,fontsize=10,color='#566273',ha='left')
fig.text(.28,.132,'Methods: SVM and L1 logistic regression using structural network features; repeated cross-validation.',fontsize=9,color='#566273')
fig.text(.28,.096,'Reference: Duarte-Carvajalino et al. (2012), NeuroImage, 59, 3784–3804.',fontsize=9,color='#566273')
fig.text(.28,.067,'This study is for context and is not directly comparable, as it used different datasets and methods.',fontsize=9,color='#566273')
fig.subplots_adjust(left=.28,right=.965,top=.86,bottom=.21)
OUT.parent.mkdir(exist_ok=True,parents=True)
fig.savefig(OUT,dpi=200,facecolor='white')
print(OUT)
