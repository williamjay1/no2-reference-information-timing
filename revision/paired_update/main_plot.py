"""Run in the supplement to regenerate the main article's first figure."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.usetex':False,'pdf.fonttype':42,'figure.facecolor':'white'})
d=Path(__file__).parent.resolve()
q=pd.read_csv(d.parent/'revision_analyses/calendar/audit/verified_devices.csv')
q=q.query("delay==72 and method=='aware_retained' and comparator=='periodic'").copy()
q['delta']=-q.difference
q=q.sort_values('delta',ascending=False)
u=pd.read_csv(d/'results/all_devices.csv')
u['delta']=100*(1-u.D_full/u.D_common)
u['instrument']=u.physical_id.str.split('::').str[-1].str.replace('Board','B',regex=False)
assert len(q)==18 and len(u)==33 and sum(q.delta>0)==12 and sum(u.delta>0)==25
ca,ro,se=[u.loc[u.study==s].sort_values('delta',ascending=False) for s in ('California_MetaSense','Rouen','SensEURCity')]
fig,axs=plt.subplots(1,3,figsize=(7.1,3.54))
fig.subplots_adjust(left=.085,right=.988,bottom=.15,top=.886,wspace=.50)
for j,(ax,dx,t) in enumerate(zip(axs,[q,pd.concat([ca,ro]),se],['(a) UK scheduling','(b) California and Rouen','(c) SensEURCity'])):
    ax.set_title(t,fontsize=8.5,fontweight='bold',pad=10)
    r=dx.delta.to_numpy()
    idx=np.arange(len(r)) if j!=1 else np.r_[np.arange(1,10),np.arange(11,17)]
    ax.set_ylim(17.65,-.65)
    ax.set_xticks([-0.5,0,0.5,1,1.5,2,2.5] if not j else [-40,-20,0,20,40,60])
    ax.set_xlim((-.69,2.61) if not j else (-45,73))
    ax.axvline(0,color='#444f59',lw=.8)
    ax.grid(axis='x',lw=.46,color='#bdc9d1',linestyle=':')
    for wins,col,m in [(r>0,'#075e89','o'),(r<0,'#ac4c17','^')]:
        ax.hlines(idx[wins],0,r[wins],color=col,lw=1.4)
        ax.scatter(r[wins],idx[wins],marker=m,s=19,color=col,zorder=3,linewidths=0)
    ax.set_yticks(idx,dx.instrument,fontsize=7.6)
    ax.tick_params(length=0,pad=3,labelsize=7.4)
    if j==1:
        for y,k in [(0,'California'),(10,'Rouen')]:
            ax.text(-44,y,k,fontsize=7.6,fontweight='bold',ha='left',va='center')
    ax.set_xlabel('RMSE reduction (ppb)' if not j else 'RMSE reduction (%)',fontsize=8.2,labelpad=5)
    for sp in ax.spines.values():sp.set_visible(False)
fig.savefig('device_effects.pdf')

