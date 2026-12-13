"""Inspect transport/peer-calibration forecasts on frozen field endpoints, with unit-free policy values."""
from pathlib import Path
import json,hashlib,sys,warnings
from datetime import datetime,timezone
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
for directory in [R.parent/'individual',R/'engine']:sys.path.insert(0,str(directory))
import forecast as fc
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def grouped_bounds(g,columns):
    groups=g.groupby(['study','site'],sort=True)
    sums=groups[columns].sum().values;n=groups.size().to_numpy()
    rng=np.random.default_rng(20261127);indices=rng.integers(len(n),size=(5000,len(n)))
    w=sums[indices].sum(axis=1)/n[indices].sum(axis=1)[:,None]
    out={}
    for j,c in enumerate(columns):
        lo,hi=np.percentile(np.expm1(w[:,j])*100,[2.5,97.5]);out[c+'_pct']=float(np.expm1(g[c].mean())*100);out[c+'_lo']=float(lo);out[c+'_hi']=float(hi)
    return out
def main(root=R):
    r=root;out=r/'evaluation';out.mkdir(exist_ok=True)
    recv=json.loads((r/'individual_signed/receipt.json').read_text())
    f=r/'individual_signed/issued.csv';assert sha(f) in recv['hashed'].values()
    z=pd.read_csv(f);d=pd.read_csv(r/'transport_controls_field/devices.csv')
    assert len(z)==len(d) and z.physical_id.equals(d.physical_id)
    z=z.merge(d[['forecast_row','physical_id','study','kind','site','evaluable','field_reason','common_hours','calendar_id','unit']+[c for c in d if c.startswith('RMSE_')]],on=['forecast_row','physical_id','study','kind','site'],validate='one_to_one')
    z['target_start']=pd.to_datetime(z.target_start,format='mixed');z['issue']=pd.to_datetime(z.issue,format='mixed');z['field_available']=z.evaluable
    hh=pd.read_parquet(r/'transport_controls_field/hourly_controls.parquet');budget=pd.read_csv(r/'transport_field/budget.csv')
    assert (budget.D_paid==budget.P_paid).all() and (budget.D_paid==budget.front_paid).all() and budget[['D_bookings','P_bookings','front_bookings']].max().max()<=4
    assert recv['issued_utc']<json.loads((r/'transport_field/verification.json').read_text())['completed_utc']
    for arm,col in [('P','se_P'),('D','se_D'),('F','se_F'),('clock','se_clock'),('shared_offset','se_shared_offset')]:
        rm=hh.groupby('forecast_row')[col].mean().pow(.5);sub=z[z.evaluable];assert np.allclose(sub.forecast_row.map(rm),sub['RMSE_'+arm],rtol=1e-8,atol=1e-9)
    for task,base in fc.TASKS.items():
        z[task+'_observed_benefit']=np.where(z.evaluable,z['RMSE_D']<z['RMSE_'+base],np.nan)
        z[task+'_selected_rmse']=np.where(z[task+'_score']>0,z['RMSE_D'],z['RMSE_'+base])
    # Whole site election uses only participants with an issued forecast before the service opening.
    vote=pd.read_csv(r/'transport_field/votes.csv')
    for item in vote.itertuples():
        t=pd.to_datetime(item.from_utc);m=(z.calendar_id==item.calendar_id);v=z[m&(z.target_start==t)&(z.issue<=t)].drop_duplicates('physical_id')
        choose=bool(v.timing_score.mean()>0) if len(v) else False
        z.loc[m,'site_vote_selected_rmse']=np.where(choose,z.loc[m,'RMSE_D'],z.loc[m,'RMSE_P'])
    z.to_csv(out/'device_decisions_and_outcomes.csv',index=False)
    z[z.kind.eq('first_move')].groupby('study').agg(registered=('physical_id','size'),scored=('evaluable','sum')).to_csv(out/'first_transfer_flow.csv')
    rows=[];value=[];site_comps=[]
    for kind,k in z[z.evaluable].groupby('kind'):
        for label,g in [('combined',k)]+list(k.groupby('study')):
            g=g.copy()
            for v in fc.metrics(g,kind):v['study']=label;rows.append(v)
            for task,base in fc.TASKS.items():
                cmp=g['RMSE_'+base];D=g.RMSE_D;c=np.where(g[task+'_context']>0,D,cmp)
                selected=g[task+'_selected_rmse']
                for key,b in [('vs_full',D),('vs_comparator',cmp),('vs_context',c)]:g[key]=np.log(selected/b)
                if task=='timing':g['site_vote_vs_P']=np.log(g.site_vote_selected_rmse/cmp)
                cols=['vs_full','vs_comparator','vs_context']+(['site_vote_vs_P'] if task=='timing' else [])
                roles={'kind':kind,'study':label,'task':task,'n':len(g),'sites':g.dest_key.nunique(),'tie_D_comparator':int(np.isclose(D,cmp,atol=1e-10,rtol=1e-10).sum()),'unit':g.unit.iloc[0] if g.unit.nunique()==1 else 'mixed'}
                value.append(dict(**roles,**grouped_bounds(g,cols)))
        for (study,site),g in k.groupby(['study','site']):
            for row in fc.metrics(g,kind):
                if row['rule'] in ['context','personal']:site_comps.append(dict(study=study,site=site,**row))
    pd.DataFrame(rows).to_csv(out/'performance.csv',index=False);pd.DataFrame(value).to_csv(out/'deployment_value.csv',index=False);pd.DataFrame(site_comps).to_csv(out/'stations.csv',index=False)
    print(pd.DataFrame(rows).query("study=='combined' and test=='first_move'")[['task','rule','n','benefit','predicted','TP','FP','FN','TN','BA','AUC','within_site_AUC','within_pairs','within_24h_AUC','within_24h_pairs']].to_string(index=False))
    print(pd.DataFrame(value).query("study=='combined'").to_string(index=False))
    (out/'verified.json').write_text(json.dumps(dict(issued=sha(f),outcomes=sha(r/'transport_controls_field/devices.csv'),comparison_time=datetime.now(timezone.utc).isoformat(),paired_loss_rows=len(hh),paid_hours_each=int(budget.D_paid.sum()),H_delivered=int(budget.D_delivered.sum()),P_delivered=int(budget.P_delivered.sum()),blocks=len(budget),purchases_and_RMSEs_independently_checked=True),indent=2))
if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);main()
