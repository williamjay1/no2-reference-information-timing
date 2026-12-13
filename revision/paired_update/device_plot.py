"""From the supplement's paired_update directory run python device_plot.py."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'text.usetex':False,'pdf.fonttype':42,'figure.facecolor':'white'})
d=Path(__file__).resolve().parent
a=pd.read_csv(d/'results/all_devices.csv')
b=pd.read_csv(d.parent/'kalman_controls/results/device_rmse.csv')
assert np.allclose(a.D_full,b.D_full) and (a.physical_id==b.physical_id).all()
a['D_fixed']=b.D_frozen_slopes
a['D_zero']=b.D_zero_coefficient_noise
cols=['D_common','D_private','D_fixed','D_zero']
for c in cols:a[c]=(1-a.D_full/a[c])*100
fig,axs=plt.subplots(1,4,figsize=(7.1,5.75),sharey=True)
fig.subplots_adjust(left=.128,right=.988,bottom=.113,top=.916,wspace=.10)
x=a.sort_values(['study','D_common'],ascending=[True,False])
labels=[s.split('::')[-1] for s in x.physical_id]
idx=np.arange(len(x))
limits=(-55,85)
lo=x[cols].min().min()
hi=x[cols].max().max()
print('Plot limits',lo,hi)
limits=(np.floor(lo/10)*10-3,np.ceil(hi/10)*10+3)
for j,(ax,c,t) in enumerate(zip(axs,cols,['Shared offset','Private offset','Fixed slopes','Zero coefficient\nnoise'])):
    ax.set_xlim(limits);ax.set_ylim(len(x)-.35,-.65)
    ax.set_title(t,fontsize=9.2,fontweight='bold',pad=6)
    ax.axvspan(limits[0],0,color='#fcf6ef',zorder=-2)
    for k in [8.5,14.5]:ax.axhline(k,color='#697b84',lw=.7)
    ax.axvline(0,color='#353f47',lw=.85)
    ax.grid(axis='x',lw=.4,color='#b4c1c6',linestyle=':')
    for wins,col,m in [(x[c]>1e-8,'#075c87','o'),(x[c]<-1e-8,'#aa4b13','^'),(x[c].abs()<=1e-8,'#555555','s')]:
        ax.hlines(idx[wins],0,x.loc[wins,c],color=col,lw=1.1)
        ax.scatter(x.loc[wins,c],idx[wins],marker=m,s=13,color=col,zorder=3,linewidths=0)
    ax.set_xticks(np.arange(-40,81,20 if limits[1]-limits[0]<113 else 40))
    ax.set_xlim(limits)
    ax.set_yticks(idx,labels=labels,fontsize=7.6)
    ax.tick_params(length=0,pad=3,labelsize=7.5)
    for sp in ax.spines.values():sp.set_visible(False)
fig.text(.559,.024,'Change in device RMSE (%)      ← Higher error with full updating       Lower error →',ha='center',fontsize=8.6)
fig.savefig(d/'device_comparisons.pdf')

