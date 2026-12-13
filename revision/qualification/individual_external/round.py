"""Construct outcome-blind eligibility, then issue scores before opening transported endpoints."""
from pathlib import Path
import sys,warnings,shutil,hashlib,json,subprocess
from datetime import datetime,timezone
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
BASE=R.parent; T=BASE/'tests'
sys.path.insert(0,str(T))
import secondary,transport
ENGINE=secondary.ENGINE
H=pd.Timedelta(hours=1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    listing=pd.read_csv(BASE/'sourceA/legacy_move/panels.csv').to_dict('records')
    listing.append(dict(archive='prague',study='Prague_TURDATA',path=BASE/'sourceA/prague/hourly.parquet'))
    rt=secondary.configure(ENGINE)
    out=R/'short';out.mkdir(exist_ok=True)
    rows=[];roster=[];ps=[]
    for it in listing:
        p=Path(it['path']);a=rt.normalized_input(pd.read_parquet(p));study=a.study.iloc[0];assert a.study.nunique()==1 and study==it['study']
        if study=='SensEURCity':
            keys=['physical_id','site','deployment_start']
            registrations=a.groupby(keys,as_index=False).time.max().rename(columns={'time':'end'})
            for pid,regs in registrations.groupby('physical_id'):
                rr=list(regs.sort_values('deployment_start').itertuples())
                for previous,current in zip(rr,rr[1:]):
                    if previous.site==current.site or current.deployment_start>previous.end:continue
                    st=current.deployment_start
                    if previous.end==st:
                        a.loc[(a.physical_id==pid)&(a.time==st),['x','T','RH']]=np.nan
                    else:
                        assert pid=='SensEURCity::65063E' and previous.site=='OSL_REF_BRS' and current.site=='OSL_REF_KVN'
                        old=(a.physical_id==pid)&(a.site==previous.site)&(a.deployment_start==previous.deployment_start)&(a.time>=st)
                        assert a.loc[old,'x'].isna().all()
                        a=a.loc[~old].copy()
            folder=R/'inputs';folder.mkdir(exist_ok=True);p=folder/'jrc_adjudicated.parquet';a.to_parquet(p,index=False)
        meta=a.groupby(['physical_id','instrument','site','deployment_start'],as_index=False).time.agg(end='max')
        head=[]
        for pid,v in meta.groupby('physical_id'):
            v=v.sort_values(['deployment_start','end'],ascending=[True,False]).drop_duplicates(['site','deployment_start']).reset_index(drop=True)
            eligible=v.end>=v.deployment_start+408*H
            k=int(np.flatnonzero(eligible)[0]) if eligible.any() else None
            rec=dict(study=study,physical_id=pid,registered=len(v),source_eligible=k is not None,physical_moves=0,ambiguous_overlaps=0)
            if k is not None:
                src=v.iloc[k];cut=src.deployment_start+408*H
                g=a[(a.physical_id==pid)&(a.site==src.site)&(a.deployment_start==src.deployment_start)&(a.time<src.deployment_start+336*H)].copy()
                start=src.deployment_start
                prior=src
                endpoints=[]
                for j in range(k+1,len(v)):
                    cur=v.iloc[j]
                    if cur.site!=prior.site and cur.deployment_start>=cut:
                        if cur.deployment_start<prior.end:rec['ambiguous_overlaps']+=1
                        else:endpoints.append(cur)
                    prior=cur
                rec['physical_moves']=len(endpoints)
                if endpoints:
                    head.append(g);qual=secondary.short_forecast(g)
                    for i,cur in enumerate(endpoints):
                        rows.append(dict(study=study,instrument=src.instrument,physical_id=pid,origin=src.site,source_start=start,issue=cut,scheduled_issue=cut,origin_completed=True,origin_end=src.end,site=cur.site,target_start=cur.deployment_start,kind='later_move' if i else 'first_move',score=qual['score'],qualified=qual['qualified'],decision=qual['decision'],destination_score=np.nan,destination_decision=0,destination_baseline_score=np.nan))
            roster.append(rec)
        b=R/'batches'/it['archive']/'short';b.mkdir(parents=True,exist_ok=True)
        pd.concat(head).to_parquet(b/'prefix.parquet',index=False)
        ps.append(dict(study=study,path=str(p.resolve()),sha256=sha(p)))
        print(study,len(head),len(rows),flush=True)
    f=pd.DataFrame(rows);assert not f.duplicated(['study','physical_id','site','target_start']).any()
    f.to_csv(out/'forecasts.csv',index=False);pd.DataFrame(ps).to_csv(out/'panels.csv',index=False);pd.DataFrame(roster).to_csv(out/'enrollments.csv',index=False)
    hashes=[*sorted((R/'batches').glob('*/short/prefix.parquet')),out/'forecasts.csv',out/'panels.csv',out/'enrollments.csv',R/'round.py',R/'protocol.md']
    (out/'seal.json').write_text(json.dumps(dict(issued_utc=datetime.now(timezone.utc).isoformat(),files={str(p):sha(p) for p in hashes}),indent=2))
def issue():
    subprocess.run([sys.executable,str(T/'device_update.py'),'issue','--workers','3','--prefix',*[str(p) for p in sorted((R/'batches').glob('*/short/prefix.parquet'))],'--forecasts',str(R/'short/forecasts.csv'),'--engine',str(ENGINE),'--out',str(R/'gain_signed')],check=True)
def install():
    dest=R/'engine';dest.mkdir(exist_ok=True)
    for n in ['transport_protocol.md','transport_controls_protocol.md','transport_controls.py']:shutil.copy2(T/n,dest/n)
    s=(T/'transport.py').read_text(encoding='utf8')
    old="or (f.origin==f.site).any()"
    assert s.count(old)==1
    s=s.replace(old,"or ((f.kind=='first_move') & (f.origin==f.site)).any()")
    # Previous benchmark participation is represented in the cohort ledger. Skip original cohort's unused subgroup flags.
    s=s.replace('ids,moved=old_support(base)','ids=set(zip(f.loc[f.study!="Prague_TURDATA","study"],f.loc[f.study!="Prague_TURDATA","physical_id"]));moved=set()')
    (dest/'transport.py').write_text(s,encoding='utf8')
def run(module,command,path):
    subprocess.run([sys.executable,str(R/'engine'/module),command,'--tests',str(R),'--engine',str(ENGINE),'--out',str(R/path)],check=True)
if __name__=='__main__':
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    step=sys.argv[1]
    if step=='prepare':prepare();issue();install();run('transport.py','lock','transport_lock.json')
    elif step=='open':
        # The predictive model and all its external candidate values must be issued first.
        if not (R/'individual_forecast_lock.json').exists():raise ValueError('External benefit predictions have not been issued')
        run('transport.py','run','transport_field');run('transport_controls.py','lock','transport_controls_lock.json');run('transport_controls.py','run','transport_controls_field')
