"""Additional registered relocation analysis with the signed source calibration physically carried to a new site."""
from __future__ import annotations
import argparse,hashlib,json,sys,warnings
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
T=Path(__file__).resolve().parent
H=pd.Timedelta(hours=1)
POL=['P','D','front','F','half','gain']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dates(s):return pd.to_datetime(s,utc=True,format='mixed').dt.tz_localize(None)
def yes(x):return str(x).lower() in ['true','1','1.0','yes']
def lock(tests,eng):
    files=[Path(__file__),T/'transport_protocol.md',tests/'gain_signed/issued_gain_forecasts.csv',tests/'gain_signed/gain_seal.json',tests/'short/forecasts.csv',tests/'short/panels.csv',eng/'frozen/revision6_contract_controller.py',eng/'frozen/calibration_engine.py',eng/'packed_replay.py']
    files.extend(sorted(tests.glob('batches/*/short/prefix.parquet')))
    return {str(p.resolve()):sha(p) for p in files}
def origin_models(rt,tests):
    out={}
    for p in sorted(tests.glob('batches/*/short/prefix.parquet')):
        raw=rt.normalized_input(pd.read_parquet(p))
        for (study,pid,site,st),s in raw.groupby(['study','physical_id','site','deployment_start']):
            if s.time.min()<st or s.time.max()>st+335*H:raise ValueError('Overlength source projection')
            models=[];nchannels=s.deployment.nunique()
            for ch,g in s.groupby('deployment'):
                local=g.set_index('time').reindex(pd.date_range(st,periods=336,freq='h'))
                x=local[['x','T','RH']].to_numpy(float);y=local.y.to_numpy(float)
                if (np.isfinite(x[:,0])&np.isfinite(y)).sum()<72:continue
                z,guard=rt.guard_features(x,init_end=336,width=8.)
                m=rt.initialize(z,y,336,q_scale=.001,ar_share=.8,use_ar=True)
                if m['m'][-1]!=0:raise ArithmeticError('Residual prior not zero')
                models.append(dict(channel=ch,instrument=g.instrument.iloc[0],family=g.family.iloc[0],unit=g.unit.iloc[0],guard=guard,model=m,source_channels=nchannels))
            out[(str(study),str(pid),str(site),st)]=models
    return out
def transplant(source,local,times):
    model=source['model'];guard=source['guard'];x=local.set_index('time').reindex(times)[['x','T','RH']].to_numpy(float)
    x[:,0]=np.clip(x[:,0],guard['center']-guard['span'],guard['center']+guard['span'])
    valid=np.isfinite(x[:,0]);z=(np.where(np.isfinite(x),x,model['med'])-model['med'])/model['scale']
    m={**model,'phi':np.column_stack([np.ones(len(x)),z]),'valid':valid}
    return m
def linked(src,locals):
    groups=list(locals.groupby('deployment'))
    used=set();rr=[]
    for dep,g in groups:
        candidates=[s for s in src if s['unit']==g.unit.iloc[0] and str(s['family'])==str(g.family.iloc[0]) and s['instrument']==g.instrument.iloc[0]]
        exact=[s for s in candidates if s['channel']==dep]
        if len(exact)==1:matched=exact[0]
        elif len(candidates)==1 and candidates[0]['source_channels']==1 and len(groups)==1:matched=candidates[0]
        else:continue
        if matched['channel'] in used:raise ValueError('Source channel matched more than once in a target placement')
        used.add(matched['channel']);rr.append((matched,g))
    return rr
def setup_engine(eng):
    sys.path.insert(0,str(eng));import packed_replay as pk
    rt=pk.replay;rt.fixed_site_mask=pk.certified_phase_zero
    return rt
def load_kernels(rt):
    # Reuse the archived planner. The visible, checked substitutions represent the only change:
    # the available transported prior starts at arrival, not at release of destination commissioning.
    import inspect
    import revision6_contract_controller as old
    ns=dict(vars(old))
    def replace(s,a,b):
        if s.count(a)!=1:raise ValueError('The archived engine differs from the audited implementation')
        return s.replace(a,b)
    src=inspect.getsource(old._delay_utilities.py_func)
    for a,b in [('@njit(cache=True)','@njit(cache=False)'),('if t-delay<ready[d] or not valid[d,t]','if t<ready[d] or not valid[d,t]'),('if j>0:\n                    _cov_advance','if j>0 and t-delay+j>=ready[d]:\n                    _cov_advance')]:
        src=replace(src,a,b)
    exec(compile(src,'<transport_utility>','exec'),ns)
    for fn in ['_fleet_fixed','_fleet_adaptive']:
        src=inspect.getsource(getattr(old,fn).py_func)
        for a,b in [('@njit(cache=True)','@njit(cache=False)'),('if u < ready[d]:','if t < ready[d]:'),('            _advance(anchors_m[d], anchors_P[d], Fs[d], Qs[d])','            if u >= ready[d]:\n                _advance(anchors_m[d], anchors_P[d], Fs[d], Qs[d])'),('for age in range(delay):','for age in range(min(delay, t-ready[d]+1)):')]:
            src=replace(src,a,b)
        exec(compile(src,'<transport_'+fn+'>','exec'),ns)
    return ns['_fleet_fixed'],ns['_fleet_adaptive']
def services(frame):
    eps=[]
    for e in frame.sort_values('target_start').itertuples():
        if eps and e.target_start<=eps[-1][1]+H:
            a,b,keys=eps[-1];eps[-1]=(a,max(b,e.last),keys+[e.forecast_row])
        else:eps.append((e.target_start,e.last,[e.forecast_row]))
    return eps
def contract(rt,kernels,models,weights,arrivals,y):
    n=len(y);init=np.zeros(n,bool);periodic,_=rt.fixed_site_mask(n,0,init,phase=0)
    front=np.zeros(n,bool);remaining=np.zeros(n,dtype=np.int64);targets=[];ledger=[]
    for left in range(0,n,672):
        right=min(left+672,n);quota=48*(right-left)//672
        targets.append(quota);front[left:left+quota]=True;remaining[left:right]=np.arange(right-left,0,-1)
        ledger.append(dict(left=left,right=right,quota=quota,free_destination=0))
    kf,ka=kernels
    def pack():return rt._prepare(models,y,arrivals,init)
    a=ka(*pack(),weights,np.array(targets,dtype=np.int64),remaining,0,672,4,rt.POLICIES['risk_fixed'],240,1.25,12,72,True,True)
    arms={'D':dict(pred=np.maximum(0,a[0]),q=a[2],delivered=a[3],start=a[5])}
    for key,q in [('P',periodic),('front',front)]:
        pred,_,succ=kf(*pack(),q,72,True)
        arms[key]=dict(pred=np.maximum(0,pred),q=q,delivered=succ)
    for z in ledger:
        sl=slice(z['left'],z['right'])
        for key,arm in arms.items():
            q=arm['q'][sl];succ=arm['delivered'][sl]
            count=int((q&~np.r_[False,q[:-1]]).sum())
            if q.sum()!=z['quota'] or count>4:raise AssertionError('Paid calendar contract')
            z.update({key+'_paid':q.sum(),key+'_bookings':count,key+'_delivered':(q&succ).sum()})
        z['P_D_overlap']=int((arms['P']['q'][sl]&arms['D']['q'][sl]).sum())
    return arms,ledger
def score_item(r,idx,models,arms,times,y,vote,hourly):
    t=(times>=r.target_start+168*H)&(times<=r.target_start+671*H)
    pp=arms['P']['pred'][idx][:,t];dd=arms['D']['pred'][idx][:,t];ffront=arms['front']['pred'][idx][:,t]
    if not np.array_equal(np.isfinite(pp),np.isfinite(dd)) or not np.array_equal(np.isfinite(pp),np.isfinite(ffront)):raise AssertionError('Arm masks differ')
    f=np.stack([np.where(m['valid'],np.maximum(0,m['phi']@m['m'][:-1]),np.nan) for m in [models[i] for i in idx]])[:,t]
    if not np.array_equal(np.isfinite(f),np.isfinite(dd)):raise AssertionError('Transport prior missing on field support')
    y=y[t];valid=np.isfinite(dd)&np.isfinite(y[None,:]);count=valid.sum(axis=0);include=count>0
    def reduced(a):return np.where(valid,a,0).sum(axis=0)[include]/count[include]
    dt=times[t][include];n=len(dt)
    res=dict(common_hours=n,evaluable=n>=168,field_reason='' if n>=168 else 'under 168 common field hours')
    if not n:return res
    lam=r.origin_gain
    predictions={'P':pp,'D':dd,'front':ffront,'F':f,'half':.5*(dd+f),'gain':f+lam*(dd-f)}
    out={'forecast_row':r.forecast_row,'calendar_id':vote['calendar_id'],'time':dt,'field_age':((dt-r.target_start)/H).astype(int),'channel_count':count[include]}
    for a,p in predictions.items():
        loss=reduced((p-y[None,:])**2);out['se_'+a]=loss;res['SSE_'+a]=loss.sum();res['RMSE_'+a]=np.sqrt(loss.mean()) if n>=168 else np.nan
    out['DminusF_sq']=reduced((dd-f)**2);out['DminusF_yminusF']=reduced((dd-f)*(y[None,:]-f))
    if not np.allclose(out['se_F']-2*out['DminusF_yminusF']+out['DminusF_sq'],out['se_D']):raise AssertionError('Field quadratic identity')
    hourly.append(pd.DataFrame(out))
    res['S_FF']=res['SSE_F'];res['S_FD']=-out['DminusF_yminusF'].sum();res['S_DD']=out['DminusF_sq'].sum()
    res['site_rmse']=res['RMSE_D'] if vote['choice']=='D' else res['RMSE_P']
    return res
def statistics(v):
    stats=[];paired=[];same=[]
    v=v.copy()
    for (k,study),g in list(v.groupby(['kind','study']))+[((k,'combined'),g) for k,g in v.groupby('kind')]:
        for sub,ss in [('all',g),('never_prior_scored',g[~g.any_prior_score]),('never_prior_move_scored',g[~g.any_prior_move_score]),('qualified_timing',g[g.qualified]),('computed_gain',g[g.computed_gain])]:
            z=ss[ss.evaluable];n=len(z)
            for label,score,fav,ref in [('H240_vs_P','score','D','P'),('F_vs_D','forecast_F','F','D')]:
                scores=z[score].fillna(0)
                hat=(scores>0) if score=='score' else (scores>-.5)
                good=z['RMSE_'+fav]<z['RMSE_'+ref];tp=int((hat&good).sum());fp=int((hat&~good).sum());fn=int((~hat&good).sum());tn=int((~hat&~good).sum())
                se=tp/(tp+fn) if tp+fn else np.nan;sp=tn/(tn+fp) if tn+fp else np.nan
                r=dict(kind=k,study=study,subset=sub,action=label,enrolled=len(ss),n=n,benefit=tp+fn,predicted=tp+fp,TP=tp,FP=fp,FN=fn,TN=tn,sensitivity=se,specificity=sp,BA=(se+sp)/2,ppv=tp/(tp+fp) if tp+fp else np.nan,prevalence=(tp+fn)/n if n else np.nan,auc=roc_auc_score(good,scores) if good.nunique()==2 else np.nan)
                if len(z):
                    for a in POL:r['mean_'+a]=z['RMSE_'+a].mean() if z.unit.nunique()==1 else np.nan
                    for a,b in [('D','P'),('D','front'),('gain','D'),('gain','half'),('gain','F')]:
                        ratio=z['RMSE_'+a]/z['RMSE_'+b].replace(0,np.nan);r['relative_'+a+'_vs_'+b]=(1-ratio).mean();r['n_better_'+a+'_vs_'+b]=int((ratio<1).sum())
                    r['unit']=z.unit.iloc[0] if z.unit.nunique()==1 else 'mixed'
                stats.append(r)
                if sub!='all' or study=='combined':continue
                for site,gs in z.groupby('site'):
                    pos=gs.loc[good[gs.index]];neg=gs.loc[~good[gs.index]];values=[]
                    for a in pos.itertuples():
                        for b in neg.itertuples():
                            if a.physical_id==b.physical_id:continue
                            c=getattr(a,score);d=getattr(b,score);c=0 if pd.isna(c) else c;d=0 if pd.isna(d) else d
                            values.append((c>d)+.5*(c==d))
                    paired.append(dict(kind=k,study=study,site=site,action=label,scored=len(gs),beneficiaries=len(pos),nonbeneficiaries=len(neg),opposite_pairs=len(values),concordance=np.mean(values) if values else np.nan))
    zz=v[v.evaluable]
    for (study,pid),gg in zz.groupby(['study','physical_id']):
        f=gg[gg.kind=='first_move']
        if len(f)!=1:continue
        r=f.iloc[0]
        for a in gg[gg.kind=='later_move'].itertuples():
            same.append(dict(study=study,physical_id=pid,first_site=r.site,later_site=a.site,first_arrival=r.target_start,later_arrival=a.target_start,first_H_benefit=r.RMSE_D<r.RMSE_P,later_H_benefit=a.RMSE_D<a.RMSE_P,first_F_benefit=r.RMSE_F<r.RMSE_D,later_F_benefit=a.RMSE_F<a.RMSE_D))
    return pd.DataFrame(stats),pd.DataFrame(paired),pd.DataFrame(same)

def synthetic_check(rt,kernels):
    n=400;times=np.arange(n);x=4+np.sin(times/9)
    z=np.column_stack([x,x*.3,np.full(n,50.)]);y=6+x
    m=rt.initialize(z,y,336,q_scale=.001,ar_share=.8,use_ar=True)
    s=m.copy();s['valid']=times>=90;s['phi']=m['phi'].copy()
    y=y+.5*np.cos(times/5)
    arms,led=contract(rt,kernels,[m,s],np.ones(2),np.array([0,90]),y)
    changed=y.copy();changed[:90]+=1000
    b,_=contract(rt,kernels,[m,s],np.ones(2),np.array([0,90]),changed)
    for k in ['P','D','front']:
        a=arms[k];np.testing.assert_array_equal(a['q'],b[k]['q'])
        np.testing.assert_allclose(a['pred'][1],b[k]['pred'][1],equal_nan=True)
        assert np.isnan(a['pred'][1,:90]).all() and np.isfinite(a['pred'][1,90])
        event=np.flatnonzero(a['q'])[0];d=y.copy();d[event]+=1000
        c,_=contract(rt,kernels,[m,s],np.ones(2),np.array([0,90]),d)
        np.testing.assert_allclose(a['pred'][0,:event+73],c[k]['pred'][0,:event+73],equal_nan=True)
        if event+73<n:assert abs(a['pred'][0,event+73]-c[k]['pred'][0,event+73])>1e-4
    print('Synthetic closure, first-issued release, early model and late-arrival isolation passed.',flush=True)
def old_support(tests):
    ids=set();moved=set()
    for p in [tests/'long_field/device_results.csv',tests/'short_field/device_results.csv']:
        f=pd.read_csv(p,usecols=['study','physical_id','evaluable','kind'],dtype={'study':str,'physical_id':str})
        keep=f[f.evaluable.map(yes)]
        ids.update(zip(keep.study,keep.physical_id))
        keep=keep[keep.kind!='service'];moved.update(zip(keep.study,keep.physical_id))
    return ids,moved
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['lock','run']);ap.add_argument('--tests',type=Path,default=T)
    ap.add_argument('--engine',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();base=args.tests;out=args.out
    expected=lock(base,args.engine)
    if args.command=='lock':
        rt=setup_engine(args.engine);kernels=load_kernels(rt)
        synthetic_check(rt,kernels)
        with out.open('x',encoding='utf8') as w:json.dump(dict(locked_utc=datetime.now(timezone.utc).isoformat(),inputs=expected,synthetic_tests=True),w,indent=2)
        return
    receipt=json.loads((base/'transport_lock.json').read_text(encoding='utf8'))
    if receipt['inputs']!=expected:raise ValueError('Files differ from transport lock')
    gs=json.loads((base/'gain_signed/gain_seal.json').read_text(encoding='utf8'))
    if gs['issued_file_sha256']!=sha(base/'gain_signed/issued_gain_forecasts.csv') or gs['roster_sha256']!=sha(base/'short/forecasts.csv'):raise ValueError('Earlier prediction receipts are inconsistent')
    rt=setup_engine(args.engine);kernels=load_kernels(rt)
    src=origin_models(rt,base)
    f=pd.read_csv(base/'gain_signed/issued_gain_forecasts.csv',dtype={'physical_id':str,'instrument':str});f['forecast_row']=np.arange(len(f))
    for name in ['source_start','target_start','issue']:f[name]=dates(f[name])
    f=f[f.kind.isin(['first_move','later_move'])].copy()
    for key in ['qualified','computed_gain','origin_completed']:f[key]=f[key].map(yes)
    if (f.issue>f.target_start).any() or ((f.kind=='first_move') & (f.origin==f.site)).any():raise ValueError('Invalid move chronology')
    ids=set(zip(f.loc[f.study!="Prague_TURDATA","study"],f.loc[f.study!="Prague_TURDATA","physical_id"]));moved=set()
    f['any_prior_score']=[(a,b) in ids for a,b in zip(f.study,f.physical_id)];f['any_prior_move_score']=[(a,b) in moved for a,b in zip(f.study,f.physical_id)]
    f['forecast_F']=-f.origin_gain
    rec={r.forecast_row:dict(evaluable=False,common_hours=0,field_reason='unmatched physical target registration',transport_channels=0,calendar_id='',unit=None) for r in f.itertuples()}
    h=[];budget=[];votes=[];coverage=[];queries=[]
    for p in pd.read_csv(base/'short/panels.csv').itertuples():
        requested=f[f.study==p.study].copy()
        if requested.empty:continue
        path=Path(p.path);path=path if path.is_absolute() else (base/'short'/path)
        full=rt.normalized_input(pd.read_parquet(path))
        for site,ff in requested.groupby('site'):
            pool=full[full.site==site]
            present=pool.groupby(['physical_id','instrument','deployment_start'],as_index=False).time.max().rename(columns={'time':'last','deployment_start':'target_start'})
            ref=pool.groupby('time').y
            if ref.nunique().max()>1:raise ValueError('Inconsistent pair truth within destination')
            truth=ref.first()
            placements=ff.merge(present,on=['physical_id','instrument','target_start'],how='inner',validate='one_to_one')
            for seq,(start,end,rows) in enumerate(services(placements),1):
                cid=f'{p.study}|{site}|transport|{seq}';roster=placements[placements.forecast_row.isin(rows)].copy()
                times=pd.date_range(start,end,freq='h');y=truth.reindex(times).to_numpy(float)
                models=[];weights=[];arrivals=[];indexes={}
                for r in roster.itertuples():
                    chosen=rec[r.forecast_row]
                    chosen.update(calendar_id=cid,site_service_start=start,destination_end=r.last,unit=pool.unit.iloc[0])
                    if not r.origin_completed or pd.isna(r.issue) or r.issue>r.target_start:
                        chosen['field_reason']='no completed source commissioning decision before arrival';continue
                    origin=src.get((r.study,r.physical_id,r.origin,r.source_start),[])
                    if not origin:chosen['field_reason']='fewer than 72 paired source measurements or unlinked source';continue
                    local=pool[(pool.physical_id==r.physical_id)&(pool.instrument==r.instrument)&(pool.deployment_start==r.target_start)]
                    matches=linked(origin,local)
                    if not matches:chosen['field_reason']='no one-to-one physical channel or incompatible features/units';continue
                    indexes[r.forecast_row]=[]
                    for s,g in matches:
                        m=transplant(s,g,times);idx=len(models);models.append(m)
                        weights.append(1/len(matches));arrivals.append(int((r.target_start-start)/H));indexes[r.forecast_row].append(idx)
                        coverage.append(dict(calendar_id=cid,forecast_row=r.forecast_row,study=r.study,physical_id=r.physical_id,origin=r.origin,site=site,source_channel=s['channel'],target_channel=g.deployment.iloc[0],source_init_pairs=s['model']['init_pairs'],origin_start=r.source_start,target_start=r.target_start,origin_to_destination_days=(r.target_start-r.source_start)/pd.Timedelta(days=1),unit=s['unit']))
                    chosen['transport_channels']=len(matches)
                electorate=roster[(roster.target_start==start)&(roster.issue<=start)].drop_duplicates('physical_id')
                vote=dict(calendar_id=cid,study=p.study,site=site,from_utc=start,until_utc=end,n_voters=len(electorate),voters='|'.join(electorate.physical_id),mean_score=electorate.score.fillna(0).mean() if len(electorate) else 0.,registered=len(roster),linked=len(indexes))
                vote['choice']='D' if vote['mean_score']>0 else 'P';votes.append(vote)
                if not models:continue
                arms,blocks=contract(rt,kernels,models,np.array(weights),np.array(arrivals,dtype=int),y)
                for b in blocks:
                    b.update(calendar_id=cid,start=times[b['left']],end=times[b['right']-1],study=p.study,site=site)
                budget.extend(blocks)
                queries.append(pd.DataFrame(dict(calendar_id=cid,time=times,**{key+'_'+arm:a[arm] for key,a in arms.items() for arm in ['q','delivered']})))
                for r in roster.itertuples():
                    if r.forecast_row not in indexes:continue
                    rec[r.forecast_row].update(score_item(r,indexes[r.forecast_row],models,arms,times,y,vote,h))
    result=f.merge(pd.DataFrame.from_dict(rec,orient='index'),left_on='forecast_row',right_index=True,validate='one_to_one')
    for a in POL:
        name='RMSE_'+a
        if name not in result:result[name]=np.nan
    out.mkdir(parents=True,exist_ok=False)
    result.to_csv(out/'devices.csv',index=False)
    pd.DataFrame(budget).to_csv(out/'budget.csv',index=False);pd.DataFrame(votes).to_csv(out/'votes.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'channel_links.csv',index=False)
    (pd.concat(h,ignore_index=True) if h else pd.DataFrame()).to_parquet(out/'hourly_losses.parquet',index=False)
    (pd.concat(queries,ignore_index=True) if queries else pd.DataFrame()).to_parquet(out/'queries.parquet',index=False)
    stats,paired,same=statistics(result)
    stats.to_csv(out/'classification.csv',index=False);paired.to_csv(out/'within_site.csv',index=False);same.to_csv(out/'repeat_signs.csv',index=False)
    result.groupby(['kind','field_reason'],dropna=False).size().rename('n').to_csv(out/'flow.csv')
    summary=dict(lock=sha(base/'transport_lock.json'),completed_utc=datetime.now(timezone.utc).isoformat(),registered=len(result),scored=int(result.evaluable.sum()),field_hours=int(result.common_hours.sum()),calendars=len(votes),blocks=len(budget))
    if sum(len(q) for q in h)!=summary['field_hours']:raise AssertionError('Unequal support')
    (out/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(summary,flush=True)
if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=RuntimeWarning);main()

