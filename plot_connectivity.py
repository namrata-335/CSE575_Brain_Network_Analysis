"""Create sex-label-stratified mean connectivity heatmaps from the project files.
Run: python plot_connectivity.py --normalized /path/normalized.zip --repo /path/CSE575_Brain_Network_Analysis-main.zip
The dataset codes 0/1; verify which corresponds to male/female before relabeling.
"""
import argparse,io,re,zipfile
import numpy as np,pandas as pd,scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

def main():
 p=argparse.ArgumentParser();p.add_argument('--normalized',required=True);p.add_argument('--repo',required=True);p.add_argument('--output',default='connectivity_by_sex_label.png');a=p.parse_args()
 with zipfile.ZipFile(a.repo) as z:
  fname=next(n for n in z.namelist() if n.endswith('/data/Subject_Data.xlsx'))
  labels=pd.read_excel(io.BytesIO(z.read(fname)))
 labels=labels.loc[labels['match'].eq(True),['metainfo','Sex']].copy()
 labels['Subject_ID']=labels['metainfo'].astype(str).str.extract(r'(M\d+)')[0]
 labels=labels.dropna(subset=['Subject_ID','Sex']).drop_duplicates('Subject_ID').set_index('Subject_ID')
 groups={0:[],1:[]};ids={0:[],1:[]}
 with zipfile.ZipFile(a.normalized) as z:
  for f in z.namelist():
   if not f.endswith('.mat'):continue
   m=re.search(r'M\d+',f)
   if not m or m.group() not in labels.index:continue
   sex=int(labels.loc[m.group(),'Sex'])
   if sex not in groups:continue
   d=sio.loadmat(io.BytesIO(z.read(f)))
   vals=[v for k,v in d.items() if not k.startswith('__')]
   W=vals[0].toarray() if hasattr(vals[0], "toarray") else np.asarray(vals[0],dtype=float)
   if W.shape!=(70,70):continue
   W=(W+W.T)/2 # match team's undirected network treatment
   np.fill_diagonal(W,0)
   groups[sex].append(W);ids[sex].append(m.group())
 assert all(groups.values()),'No labeled matrices matched'
 avg={s:np.mean(groups[s],axis=0) for s in (0,1)}
 diff=avg[1]-avg[0]
 vmax=max(float(avg[s].max()) for s in (0,1));dmax=max(float(np.abs(diff).max()),1e-10)
 pastel=LinearSegmentedColormap.from_list('babyblue_pastelpink',['#68BDEB','#B4DFF5','#F7F7F7','#F4C3D4','#E784AD'],N=256)
 fig,axes=plt.subplots(1,3,figsize=(15,5.1),layout='constrained')
 for ax,s in zip(axes[:2],(0,1)):
  im=ax.imshow(avg[s],cmap='inferno',vmin=0,vmax=vmax,interpolation='nearest')
  ax.set_title(f'Sex label {s} (n={len(groups[s])})',fontsize=13,weight='bold');ax.set_xlabel('Brain region');ax.set_ylabel('Brain region')
 im2=axes[2].imshow(diff,cmap=pastel,norm=TwoSlopeNorm(vcenter=0,vmin=-dmax,vmax=dmax),interpolation='nearest')
 axes[2].set_title('Difference: label 1 − label 0',fontsize=13,weight='bold');axes[2].set_xlabel('Brain region');axes[2].set_ylabel('Brain region')
 for ax in axes:
  ax.set_xticks(np.arange(0,70,10));ax.set_yticks(np.arange(0,70,10))
 fig.colorbar(im,ax=list(axes[:2]),shrink=.75,label='Mean normalized connection weight')
 cb=fig.colorbar(im2,ax=axes[2],shrink=.75,pad=.035)
 cb.set_label('Mean weight difference (label 1 − label 0)',fontsize=10)
 cb.set_ticks([-dmax,0,dmax])
 cb.set_ticklabels([f'{-dmax:.3f}\nLabel 0 higher', '0\nEqual', f'+{dmax:.3f}\nLabel 1 higher'])
 cb.ax.tick_params(labelsize=8)
 cb.ax.text(.5,-.11,'BLUE = label 0 higher',transform=cb.ax.transAxes,ha='center',va='top',fontsize=8,color='#287CB1',weight='bold')
 cb.ax.text(.5,1.10,'PINK = label 1 higher',transform=cb.ax.transAxes,ha='center',va='bottom',fontsize=8,color='#BE5C85',weight='bold')
 fig.suptitle('Structural brain connectivity: group-average matrices',fontsize=16,weight='bold')
 fig.savefig(a.output,dpi=220,bbox_inches='tight');plt.close(fig)
 print('Matched group sizes:',{s:len(groups[s]) for s in (0,1)});print('Saved:',a.output)
 print('Note: Sex=0/1 coding must be confirmed before naming male/female.')
if __name__=='__main__':main()
