"""Verify external policy errors, locked deployment selection and paid hours independently.

Requires the analysis workspace with original local field tables and the two replay
streams. Does not import the calibration engine or either evaluation program.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
H=pd.Timedelta(hours=1)
KEY=['study','site','physical_id','start']
ARMS=['periodic','unconstrained']

def sha(f):
    with f.open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()
def dt(v):
    return pd.to_datetime(v,utc=True).dt.tz_localize(None)
def join_key(df):
    return df.sort_values(KEY,ignore_index=True)
def conf(g):
    actual=g.actual_aware.to_numpy(bool)
    predict=g.predicted.to_numpy(bool)
    return dict(TP=int((predict&actual).sum()),FP=int((predict&~actual).sum()),FN=int((~predict&actual).sum()),TN=int((~predict&~actual).sum()))

def one(root,region):
    rehearse=root/'rehearsal';src=root/region;res=root/'engine'/('test_'+region)
    inp=src/'hourly.parquet';body=pd.read_parquet(inp)
    assert json.loads((res/'run.json').read_text())['input_sha256']==sha(inp)
    digest=json.loads((rehearse/(region+'_sealed')/'seal.json').read_text())
    assert all(sha(rehearse/(region+'_sealed')/fname)==sh for fname,sh in digest['files_sha256'].items())
    comm=src/('california_commissioning.parquet' if region=='california' else 'commissioning.parquet')
    assert digest['input_sha256']==sha(comm)
    body.time=dt(body.time);body.deployment_start=dt(body.deployment_start)
    columns=['study','site','instrument','deployment','time','x','y','T','RH','physical_id']
    index=columns[:5]
    c=pd.read_parquet(comm);c.time=dt(c.time)
    assert c.hour_in_deployment.max()==335 and c.hour_in_deployment.min()==0
    expect=body[body.time<body.deployment_start+336*H]
    pd.testing.assert_frame_equal(expect[columns].sort_values(index,ignore_index=True),
                                  c[columns].sort_values(index,ignore_index=True),check_dtype=False)
    pred=pd.read_csv(rehearse/(region+'_sealed')/'predictions.csv',parse_dates=['start','operational_ready'])
    p=pred[pred.is_primary].copy()
    travel=pd.read_csv(rehearse/(region+'_transport_locations.csv'),parse_dates=['origin_start','issued_at','destination_start'])
    budget=pd.read_csv(res/'budget.csv'); pervisit=[]; perblock=[]
    for site in pd.read_csv(res/'site_calendars.csv').itertuples(index=False):
        f=body[(body.study==site.study)&(body.site==site.site)]
        with np.load(res/site.stream,allow_pickle=False) as z:
            clock=pd.DatetimeIndex(z['times']);y=z['y']
            assert clock[0]==f.deployment_start.min() and clock[-1]==f.time.max()
            truth=f.groupby('time').y
            assert truth.nunique().max()<=1 and np.allclose(truth.first().reindex(clock),y,equal_nan=True)
            given=np.zeros(len(clock),bool); arrivals=[]; seen=[]
            for i,(sensor,deploy,ident) in enumerate(zip(z['instrument'],z['deployment'],z['physical_id'])):
                g=f[f.instrument.eq(sensor)&f.deployment.eq(deploy)].set_index('time').sort_index()
                assert len(g) and set(g.physical_id)=={ident}
                start=g.deployment_start.iloc[0]; end=g.index.max(); age=np.array((clock-start)/H).astype(int)
                signal=g.x.reindex(clock).notna().to_numpy(); valid=signal&np.isfinite(y)
                assert not (signal&(age<0)).any()
                enroll=int((valid&(age>=0)&(age<336)).sum()); enrolled=enroll>=72
                given|=(clock>=start)&(clock<=end)&(age<336)
                if enrolled: arrivals.append(clock.get_loc(start)+408)
                assert z['commissioning_eligible'][i]==enrolled
                post=valid & (age>=336)&enrolled
                common=valid&(age>=576)&enrolled
                assert np.array_equal(post,z['post336_pair_mask'][i]) and np.array_equal(common,z['score_mask'][i])
                available=valid&(age>=408)&enrolled
                for arm in ARMS:assert np.array_equal(np.isfinite(z['pred_'+arm][i])&np.isfinite(y),available)
                seen.append((ident,start,end,deploy,i,enroll,post,common))
            assert np.array_equal(given,z['setup'])
            origin=min(arrivals) if arrivals else len(clock); assert z['block_origin']==origin
            for arm in ARMS:assert not np.any(z['query_'+arm]&(given|(np.arange(len(clock))<origin)))
            for j,l in enumerate(range(origin,len(clock),672)):
                r=min(l+672,len(clock)); sl=slice(l,r)
                q=min((48*(r-l))//672,(~given[sl]).sum())
                record=budget[(budget.study==site.study)&(budget.site==site.site)&(budget.block_index==j)].iloc[0]
                actual={a:int(z['query_'+a][sl].sum()) for a in ARMS}
                assert all(actual[a]==q==record[a+'_paid'] for a in ARMS)
                assert record.feasible==q and record.free_setup_hours==given[sl].sum()
                perblock.append(dict(study=site.study,site=site.site,block=j,left=l,right_exclusive=r,quota=int(q),**actual))
            visits={}
            for row in seen: visits.setdefault(tuple(row[:2]),[]).append(row)
            for (ident,start),rs in visits.items():
                legal=[(idx,post,score) for _,_,_,_,idx,enrolled,post,score in rs if enrolled>=72]
                if not legal: continue
                scores=np.stack([a[2] for a in legal]);n=scores.sum(axis=0); observed=n>0
                post=int(np.logical_or.reduce([a[1] for a in legal]).sum())
                hours=int(observed.sum())
                vector={}
                for ar in ARMS:
                    sq=np.sum([np.where(score,(z['pred_'+ar][idx]-y)**2,0.) for idx,_,score in legal],axis=0)
                    vector['rmse_'+ar]=float(np.sqrt(np.mean(sq[observed]/n[observed]))) if hours else np.nan
                pervisit.append(dict(study=site.study,site=site.site,physical_id=ident,start=start,end=max(r[2] for r in rs),post336_pairs=post,hours=hours,evaluable=(post>=672 and hours>=168),**vector))
    visits=pd.DataFrame(pervisit); rows=[]
    for rec in p.itertuples(index=False):
        g=visits[visits.physical_id.eq(rec.physical_id)].sort_values(['start','site'])
        origin=g.iloc[0]; canonical=origin.start+408*H
        assert rec.site==origin.site and rec.start==origin.start and rec.operational_ready==canonical
        dest=travel[travel.physical_id.eq(rec.physical_id)].iloc[0]
        assert dest.issued_at==canonical and dest.origin==origin.site and dest.predict_benefit==rec.predict_benefit
        assert np.isclose(dest.predicted_log_gain,rec.predicted_log_gain)
        regs=body[body.physical_id.eq(rec.physical_id)].groupby('site').size()
        roster=(body[body.physical_id.eq(rec.physical_id)].groupby(['site','deployment']).agg(start=('deployment_start','min'),end=('time','max')).reset_index().sort_values(['start','site']))
        proposed=roster[(roster.start>canonical)&((roster.end-roster.start)/H+1>=1008)]
        assert bool(len(proposed))==bool(dest.destination_eligible)
        selected=[('first stay',origin,0.)]
        if len(proposed):
            future=proposed.iloc[0];assert future.site==dest.destination and future.start==dest.destination_start
            lead=(future.start-canonical)/pd.Timedelta(days=1);assert np.isclose(lead,dest.days_of_notice)
            sg=g[(g.site==future.site)&(g.start==future.start)]
            assert len(sg)==1
            selected.append(('later deployment',sg.iloc[0],lead))
        for stage,entry,days in selected:
            row=entry.to_dict();row.update(endpoint=stage,origin=origin.site,issued_at=canonical,days_of_notice=days,predicted=bool(rec.predict_benefit),predicted_log_gain=rec.predicted_log_gain)
            row['actual_aware']=bool(row['rmse_periodic']>row['rmse_unconstrained']) if row['evaluable'] else None
            rows.append(row)
    return pd.DataFrame(rows),perblock

def main():
    ap=argparse.ArgumentParser();ap.add_argument('work_root',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args()
    root=args.work_root; out=args.out;out.mkdir(exist_ok=True,parents=True)
    lock=json.loads((root/'rehearsal/new_studies_lock.json').read_text())
    assert all(sha(root/n.replace('\\','/'))==v for n,v in lock['sha256'].items())
    first=min(f.stat().st_mtime_ns for region in ('california','swiss') for f in (root/f'engine/test_{region}/streams').glob('*.npz'))
    release=pd.Timestamp(first,unit='ns',tz='UTC')
    assert release>pd.Timestamp(lock['utc'])
    allrows=[];blocks=[]
    for region in ('california','swiss'):
        r,b=one(root,region);allrows.append(r);blocks+=b
    df=pd.concat(allrows,ignore_index=True)
    published=pd.read_csv(root/'rehearsal/outcomes/new_device_results.csv',parse_dates=['start'])
    matched=df.merge(published,on=KEY+['endpoint'],suffixes=('','_rep'),validate='one_to_one')
    assert len(matched)==len(df)==len(published)
    assert (matched.predicted==matched.predict_benefit).all()
    for k in ('post336_pairs','hours','evaluable'):
        assert (matched[k]==matched[k+'_rep']).all(),k
    for ar in ARMS:
        k='rmse_'+ar
        score=matched[matched.evaluable]
        assert np.allclose(score[k],score[k+'_rep'],atol=1e-10,rtol=0)
    reports=[]; budgets=pd.DataFrame(blocks)
    for (source,ep),g in df.groupby(['study','endpoint']):
        e=g[g.evaluable];gain=e.rmse_periodic-e.rmse_unconstrained
        reports.append(dict(study=source,endpoint=ep,enrolled=len(g),scored=len(e),hours=int(e.hours.sum()),predicted_aware=int(g.predicted.sum()),
                            periodic=float(e.rmse_periodic.mean()) if len(e) else None,aware=float(e.rmse_unconstrained.mean()) if len(e) else None,
                            gain5=int((gain/e.rmse_periodic>=.05).sum()),harm5=int((gain/e.rmse_periodic<=-.05).sum()),**conf(e)))
    df.to_csv(out/'independent_new_device_rows.csv',index=False)
    budgets.to_csv(out/'independent_new_budgets.csv',index=False)
    audit=dict(local_seal=lock['utc'],digest_entries=len(lock['sha256']),first_real_stream_utc=release.isoformat(),
               interval_seconds=(release-pd.Timestamp(lock['utc'])).total_seconds(),report=reports,
               declared_stations={'California':'Donovan, El Cajon, Shafter; 3 co-transported boxes each with 3 different boards','Switzerland':'one physical regulatory location, Haerkingen, during two campaigns'},
               per_campaign_paid=[{'study':s[0],'site':s[1],'blocks':len(v),'periodic':int(v.periodic.sum()),'aware':int(v.unconstrained.sum())} for s,v in budgets.groupby(['study','site'])])
    (out/'independent_new_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()

