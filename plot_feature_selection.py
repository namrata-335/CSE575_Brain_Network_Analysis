from pathlib import Path
import zipfile, io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parent
ZIP=ROOT.parent/'CSE575_Brain_Network_Analysis-main.zip'
with zipfile.ZipFile(ZIP) as z:
    path=next(p for p in z.namelist() if p.endswith('/results/selected_features.csv'))
    df=pd.read_csv(io.BytesIO(z.read(path)))
top=df.sort_values('svm_kbest_selected_freq',ascending=False).head(20).iloc[::-1]
colors={'comm':'#487EA7','ebc':'#E3A35A','cluster':'#7BAA91','pagerank':'#B68DBD'}
labels={'comm':'Communicability','ebc':'Edge betweenness','cluster':'Clustering coefficient','pagerank':'PageRank'}
fig,ax=plt.subplots(figsize=(12.4,9.1))
fig.patch.set_facecolor('white')
fig.subplots_adjust(left=.245,right=.94,top=.865,bottom=.245)
y=np.arange(len(top))
ax.barh(y,top['svm_kbest_selected_freq']*100,color=[colors.get(g,'#888888') for g in top['group']],height=.69)
ax.set_yticks(y,top['feature'],fontsize=10)
ax.set_xlim(0,108)
ax.set_xticks([0,20,40,60,80,100],labels=['0%','20%','40%','60%','80%','100%'])
ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
for yi,val in zip(y,top['svm_kbest_selected_freq']*100):ax.text(val+1.2,yi,f'{val:.0f}%',va='center',fontsize=9.5,color='#303846')
for s in ['top','right','left']:ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#C5CAD1')
ax.tick_params(axis='y',length=0,pad=9)
ax.tick_params(axis='x',length=0,pad=8,labelsize=10)
fig.text(.065,.958,'Figure 3  |  Most consistently selected network features',fontsize=18,weight='bold',color='#202B3A')
fig.text(.065,.921,'Top 20 features in the SVM + SelectKBest model  •  selection frequency across validation training folds',fontsize=10.5,color='#5B6470')
handles=[Patch(facecolor=colors[k],label=labels[k]) for k in ['comm','ebc','cluster','pagerank'] if k in set(top['group'])]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.183),ncol=len(handles),frameon=False,fontsize=10)
fig.text(.065,.082,'Methods: Feature selection was performed within cross-validation training folds; frequency is the fraction of folds selecting a feature.',fontsize=9,color='#56606C')
fig.text(.065,.057,'Note: Selection frequency indicates consistency, not feature importance or a statistically significant biological difference.',fontsize=9,color='#56606C')
fig.text(.065,.143,'Feature key:  ebc_pair_21_28 = edge betweenness centrality for the connection between regions 21 and 28',fontsize=9.1,color='#485362')
fig.text(.065,.119,'                         comm_pair_58_63 = communicability between regions 58 and 63 (one region pair)',fontsize=9.1,color='#485362')
out=ROOT/'feature_selection_frequency.png'
fig.savefig(out,dpi=220,facecolor='white')
print(out)
