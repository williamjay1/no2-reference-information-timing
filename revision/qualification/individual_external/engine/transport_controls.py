"""Score two mechanism controls on the completed transported field replay's exact H240 purchases."""
from __future__ import annotations
import argparse,json,warnings
from collections import deque
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import transport as tr

T=Path(__file__).resolve().parent
H=pd.Timedelta(hours=1)
def harmonic(times):
    ang=np.asarray(times.hour)*2*np.pi/24
    return np.column_stack([np.ones(len(times)),np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang)])

def initialize_clock(times,y):
    phi=harmonic(times)
    ok=np.isfinite(y)
    if ok.sum()<72:raise ValueError('Clock seed has fewer reference hours than source eligibility')
    a=phi[ok];response=y[ok]
    penalty=np.diag([.01,1.,1.,1.,1.])
    precision=a.T@a+penalty;beta=np.linalg.solve(precision,a.T@response)
    residual=y-phi@beta
    var=max(float(np.mean(residual[ok]**2)),1.)
    consecutive=ok[1:]&ok[:-1];rho=0.
    if consecutive.sum()>=24:
        previous=residual[:-1][consecutive];current=residual[1:][consecutive]
        rho=float(np.clip(previous@current/max(previous@previous,1e-8),0,.95))
    cov=np.zeros((6,6));cov[:-1,:-1]=var*min((1+rho)/max(1-rho,.05),20)*np.linalg.inv(precision)
    cov[-1,-1]=var*.8
    return dict(m=np.r_[beta,0.],P=cov,F=np.r_[np.ones(5),rho],Q=np.r_[var*.001,np.full(4,var*.00005),var*.8*(1-rho*rho)],r=max(var*.2,.2))

def first_available_shared_offset(fleet,truth,query):
    # fleet is one row per physical instrument. Nonresident and non-reporting instruments contribute no value.
    mid=np.nanmedian(fleet,axis=0);offset=np.zeros(len(truth));used=np.zeros(len(truth),dtype=int)
    hist=deque(maxlen=24)
    for t in range(len(truth)):
        u=t-73
        if u>=0 and query[u] and np.isfinite(truth[u]) and np.isfinite(mid[u]):
            hist.append(truth[u]-mid[u])
        used[t]=len(hist);offset[t]=np.median(hist) if hist else 0.
    return offset,used

def inputs(base,eng):
    transport=base/'transport_field'
    files=[Path(__file__),T/'transport_controls_protocol.md',T/'transport.py',base/'transport_lock.json',base/'short/panels.csv']
    files.extend(transport/n for n in ['hourly_losses.parquet','queries.parquet','channel_links.csv','budget.csv','devices.csv'])
    files.extend(sorted(base.glob('batches/*/short/prefix.parquet')))
    files.extend([eng/'frozen/calibration_engine.py',eng/'frozen/revision6_contract_controller.py'])
    return {str(p):tr.sha(p) for p in files}

def source_references(base,rt):
    refs={}
    for p in sorted(base.glob('batches/*/short/prefix.parquet')):
        d=rt.normalized_input(pd.read_parquet(p))
        for (study,site,pid,start),g in d.groupby(['study','site','physical_id','deployment_start']):
            ref=g.groupby('time').y
            if ref.nunique().max()>1:raise ValueError('Inconsistent source station reference')
            tim=pd.date_range(start,periods=336,freq='h')
            refs[(study,site,pid,start)]=(tim,ref.first().reindex(tim).to_numpy(float))
    return refs

def summarize(d):
    summaries=[]
    groups=list(d.groupby(['kind','study','site']))+[((k,ss,'all_sites'),g) for (k,ss),g in d.groupby(['kind','study'])]+[((k,'combined','all_sites'),g) for k,g in d.groupby('kind')]
    for (kind,study,site),g in groups:
        z=g[g.evaluable];x=dict(kind=kind,study=study,site=site,enrolled=len(g),scored=len(z),hours=int(z.common_hours.sum()))
        for a in ['D','F','clock','shared_offset']:x['mean_RMSE_'+a]=z['RMSE_'+a].mean()
        for a in ['clock','shared_offset']:
            dif=z['RMSE_'+a]-z.RMSE_D
            x.update({a+'_minus_D':dif.mean(),a+'_D_wins':int((dif>0).sum()),a+'_D_ties':int((dif==0).sum()),a+'_D_losses':int((dif<0).sum()),a+'_median_relative_improvement':(1-z.RMSE_D/z['RMSE_'+a].replace(0,np.nan)).median()})
        summaries.append(x)
    return pd.DataFrame(summaries)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['lock','run'])
    ap.add_argument('--engine',type=Path,required=True);ap.add_argument('--tests',type=Path,default=T);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();base=a.tests;old=base/'transport_field';out=a.out
    seal=inputs(base,a.engine)
    if a.command=='lock':
        f=np.array([[1.]*77,[3.]*77]);y=np.full(77,19.);q=np.zeros(77,bool);q[1]=True
        offset,_=first_available_shared_offset(f,y,q)
        assert np.array_equal(offset[:74],np.zeros(74)) and np.all(offset[74:]==17)
        with out.open('x',encoding='utf8') as f:json.dump(dict(locked_utc=datetime.now(timezone.utc).isoformat(),inputs=seal),f,indent=2)
        return
    signed=base/'transport_controls_lock.json'
    if seal!=json.loads(signed.read_text(encoding='utf8'))['inputs']:raise ValueError('Comparator seal mismatch')
    rt=tr.setup_engine(a.engine);fixed=tr.load_kernels(rt)[0]
    refs=source_references(base,rt);models=tr.origin_models(rt,base)
    enroll=pd.read_csv(old/'devices.csv',dtype={'study':str,'physical_id':str})
    for key in ['source_start','target_start']:enroll[key]=tr.dates(enroll[key])
    links=pd.read_csv(old/'channel_links.csv');links.target_start=tr.dates(links.target_start);links.origin_start=tr.dates(links.origin_start)
    hours=pd.read_parquet(old/'hourly_losses.parquet');queries=pd.read_parquet(old/'queries.parquet');ledger=pd.read_csv(old/'budget.csv')
    if hours.duplicated(['forecast_row','time']).any() or queries.duplicated(['calendar_id','time']).any():raise AssertionError('Original ledgers have duplicate keys')
    new=[];clock_seeds=[];audit=[];csvpanels=pd.read_csv(base/'short/panels.csv')
    for p in csvpanels.itertuples():
        if p.study not in links.study.unique():continue
        panel_path=Path(p.path);panel_path=panel_path if panel_path.is_absolute() else base/'short'/panel_path
        full=rt.normalized_input(pd.read_parquet(panel_path))
        for (cid,site),loc in links[links.study==p.study].groupby(['calendar_id','site']):
            query=queries[queries.calendar_id==cid].sort_values('time')
            ts=pd.DatetimeIndex(query.time);n=len(ts)
            assert ts.equals(pd.date_range(ts[0],periods=n,freq='h'))
            target=full[full.site==site];truth=target.groupby('time').y.first().reindex(ts).to_numpy(float)
            q=query.D_q.to_numpy(bool);success=query.D_delivered.to_numpy(bool)
            if int(q.sum())!=ledger[ledger.calendar_id==cid].D_paid.sum():raise AssertionError('Changed H240 attempts')
            eligible=loc[['forecast_row','physical_id','origin','origin_start','target_start']].drop_duplicates()
            by_src={};seeds=[];init=[];ready=[]
            for origin,g in eligible.groupby('origin'):
                seed=g.sort_values(['target_start','origin_start','physical_id']).iloc[0]
                t0=seed.target_start;kt,ky=refs[(p.study,origin,seed.physical_id,seed.origin_start)]
                m=initialize_clock(kt,ky);m.update(phi=harmonic(ts),valid=np.asarray(ts>=t0))
                by_src[origin]=len(seeds);seeds.append(m);ready.append(int((t0-ts[0])/H))
                clock_seeds.append(dict(calendar_id=cid,study=p.study,origin=origin,site=site,seed=seed.physical_id,source_start=seed.origin_start,source_hours=int(np.isfinite(ky).sum()),target_group_start=t0))
            paid_truth=np.where(q,truth,np.nan)
            packed=rt._prepare(seeds,paid_truth,np.array(ready),np.zeros(n,bool))
            pred,_,got=fixed(*packed,q,72,True);pred=np.maximum(0,pred)
            if not np.array_equal(got,success):raise AssertionError('Changed H240 delivery ledger')
            frozen={};fleet=[]
            for key,grp in loc.groupby('forecast_row'):
                channel_predictions=[]
                for r in grp.itertuples():
                    src=models[(r.study,r.physical_id,r.origin,r.origin_start)];s=next(v for v in src if v['channel']==r.source_channel)
                    ch=target[(target.physical_id==r.physical_id)&(target.deployment==r.target_channel)&(target.deployment_start==r.target_start)]
                    if ch.empty:raise ValueError('Registered destination channel missing')
                    m=tr.transplant(s,ch,ts);val=np.maximum(0,m['phi']@m['m'][:-1])
                    channel_predictions.append(np.where(m['valid'],val,np.nan))
                block=np.stack(channel_predictions);frozen[int(key)]=block;fleet.append(np.nanmedian(block,axis=0))
            offset,used=first_available_shared_offset(np.stack(fleet),paid_truth,q)
            audit.append(dict(calendar_id=cid,paid_hours=int(q.sum()),delivered=int(got.sum()),prior_paid=int(ledger[ledger.calendar_id==cid].D_paid.sum()),shared_offset_hours=int((used>0).sum())))
            for r in eligible.itertuples():
                original=hours[hours.forecast_row==r.forecast_row].sort_values('time')
                if not len(original):continue
                ix=ts.get_indexer(original.time);f=frozen[r.forecast_row][:,ix];t=truth[ix];counts=np.isfinite(f).sum(axis=0)
                if np.any(ix<0) or not np.array_equal(counts,original.channel_count.to_numpy()) or not np.isfinite(t).all():raise AssertionError('Comparator field support changed')
                base_loss=np.nansum((f-t)**2,axis=0)/counts
                np.testing.assert_allclose(base_loss,original.se_F,rtol=1e-10,atol=1e-8)
                fixed_shared=np.maximum(0,f+offset[ix]);clock=pred[by_src[r.origin],ix]
                if not np.isfinite(clock).all():raise AssertionError('No matched clock output')
                new.append(pd.DataFrame(dict(forecast_row=r.forecast_row,time=ts[ix],se_clock=(clock-t)**2,se_shared_offset=np.nansum((fixed_shared-t)**2,axis=0)/counts,clock_prediction=clock,common_offset=offset[ix],offset_innovations=used[ix])))
    added=pd.concat(new,ignore_index=True)
    paired=hours.merge(added,on=['forecast_row','time'],how='outer',validate='one_to_one',indicator=True)
    if not paired._merge.eq('both').all() or len(paired)!=len(hours):raise AssertionError('Mismatch with original field-hour keys')
    paired=paired.drop(columns='_merge');agg=paired.groupby('forecast_row').agg(n=('time','size'),SSE_clock=('se_clock','sum'),SSE_shared_offset=('se_shared_offset','sum'))
    d=enroll.merge(agg,left_on='forecast_row',right_index=True,how='left',validate='one_to_one')
    if not np.array_equal(d.n.fillna(0),d.common_hours):raise AssertionError('Changed enrolled endpoint count')
    for k in ['clock','shared_offset']:d['RMSE_'+k]=np.where(d.evaluable,np.sqrt(d['SSE_'+k]/d.n.replace(0,np.nan)),np.nan)
    out.mkdir(parents=True,exist_ok=False);paired.to_parquet(out/'hourly_controls.parquet',index=False)
    x=summarize(d);x.to_csv(out/'mechanism_summary.csv',index=False);d.to_csv(out/'devices.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'budget_audit.csv',index=False);pd.DataFrame(clock_seeds).to_csv(out/'clock_sources.csv',index=False)
    receip=dict(locked_sha=tr.sha(signed),scored=int(d.evaluable.sum()),paired_rows=len(paired),purchase_hours=sum(v['paid_hours'] for v in audit),delivered=sum(v['delivered'] for v in audit),finished_utc=datetime.now(timezone.utc).isoformat())
    (out/'verification.json').write_text(json.dumps(receip,indent=2),encoding='utf8')
    print(x[x.study=='combined'].round(4).to_string(index=False))
if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);main()

