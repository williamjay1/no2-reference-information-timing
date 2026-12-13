"""Strict-release two-arm field replay. CLI inputs are hourly data for documented colocations."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR",str(Path(__file__).resolve().parent/"numba_cache"))
sys.path.insert(0,str(Path(__file__).resolve().parent/"frozen"))
import numpy as np
import pandas as pd
from calibration_engine import guard_features,initialize
from fixed_schedules import fixed_site_mask
from revision6_contract_controller import _prepare,_fleet_adaptive,run_site_fixed,POLICIES

HOUR=pd.Timedelta(hours=1)
SETUP,DELAY,DEFER,BLOCK,BUDGET,MAX_STARTS=336,72,168,672,48,4
ARMS=("periodic","unconstrained")

def normalized_input(frame):
    data=frame.copy()
    required={"study","site","instrument","deployment","time","x","y","T","RH"}
    if required-set(data):
        raise ValueError(f"Missing hourly columns {sorted(required-set(data))}")
    for key in ("study","site","instrument","deployment"):
        if data[key].isna().any():raise ValueError("Missing "+key)
        data[key]=data[key].astype(str)
    # Normalize tz-aware timestamps to UTC, leave recorded naive clocks numerically identical.
    def timestamp(x):
        return pd.to_datetime(x,utc=True,format="mixed").dt.tz_localize(None)
    data["time"]=timestamp(data.time)
    if "deployment_start" not in data:
        data["deployment_start"]=data.groupby(["study","site","instrument","deployment"]).time.transform("min")
    else:
        data["deployment_start"]=timestamp(data.deployment_start)
    if "unit" not in data:
        # RAMP's published shared reference channel is in ppb; no conversion is applied.
        data["unit"]=data.study.map({"Pittsburgh_RAMP":"ppb"}).fillna("native")
    if "physical_id" not in data:data["physical_id"]=data.study+"::"+data.instrument
    if "family" not in data:data["family"]=""
    if data[["unit","physical_id","deployment_start","time"]].isna().any().any():
        raise ValueError("Missing units, IDs or clock")
    for col in ("x","T","RH","y"):
        data[col]=pd.to_numeric(data[col],errors="raise")
        if np.isinf(data[col]).any():raise ValueError("Inf in "+col)
    if data.duplicated(["study","site","instrument","deployment","time"]).any():raise ValueError("Repeated channel-hour")
    if not (data.time.dt.floor("h")==data.time).all() or not (data.deployment_start.dt.floor("h")==data.deployment_start).all():
        raise ValueError("All clocks must refer to whole hours")
    if (data.time<data.deployment_start).any():raise ValueError("Rows precede emplacement")
    return data.sort_values(["study","site","instrument","deployment","time"]).reset_index(drop=True)

def site_fleet(g):
    if g.unit.nunique()!=1:raise ValueError("Incompatible reference units within site")
    # Planned boundaries can be supplied explicitly; in their absence the adapter must furnish the full time grid.
    start=g.deployment_start.min()
    stop=g.time.max()
    if "site_end" in g and g.site_end.notna().any():
        ends=pd.to_datetime(g.site_end.dropna(),utc=True).dt.tz_localize(None).unique()
        if len(ends)!=1 or pd.Timestamp(ends[0])<stop:raise ValueError("Invalid campaign end")
        stop=pd.Timestamp(ends[0])
    times=pd.date_range(start,stop,freq="h");n=len(times)
    ref=g.groupby("time").y
    if ref.nunique().max()>1:raise ValueError("Inconsistent shared reference at same hour")
    y=ref.first().reindex(times).to_numpy(dtype=float)
    records=[]; models=[]; active=[]; init=np.zeros(n,dtype=bool)
    for (uid,dep),f in g.groupby(["instrument","deployment"],sort=True):
        for col in ("physical_id","deployment_start","unit","family"):
            if f[col].nunique(dropna=False)!=1:raise ValueError("Nonconstant channel metadata "+col)
        row=f.iloc[0]
        begin=row.deployment_start; end=f.time.max()
        left=int((begin-start)/HOUR);right=int((end-start)/HOUR)+1
        local=f.set_index("time").reindex(times[left:right]);X=local[["x","T","RH"]].to_numpy(float)
        # Setup fit preserves each device's original paired measurements. The site reference is shared after commissioning.
        local_y=local.y.to_numpy(dtype=float)
        # The external emplacement timetable closes a setup permission on departure, even for
        # a short or completely silent instrument. Its future measurement coverage never does.
        init[left:min(left+SETUP,right)]=True
        pairs=np.isfinite(X[:,0])&np.isfinite(local_y)
        num_init=int(pairs[:SETUP].sum())
        valid=np.zeros(n,bool);valid[left:right]=np.isfinite(X[:,0])
        record=dict(study=row.study,site=row.site,instrument=uid,physical_id=row.physical_id,
            deployment=dep,family=row.family,unit=row.unit,start=begin,end=end,
            operational_ready=begin+(SETUP+DELAY)*HOUR,score_from=begin+(SETUP+DELAY+DEFER)*HOUR,
            init_pairs=num_init,commissioning_eligible=num_init>=72)
        records.append(record)
        if num_init<72:continue
        Xg,_=guard_features(X,init_end=SETUP,width=8.)
        m=initialize(Xg,local_y,SETUP,q_scale=.001,ar_share=.8,use_ar=True)
        phi=np.zeros((n,m["phi"].shape[1]));phi[left:right]=m["phi"];m.update(phi=phi,valid=valid)
        models.append(m);active.append(len(records)-1)
    meta=pd.DataFrame(records)
    ids=np.array(active,dtype=int)
    anchors=np.array([int((meta.iloc[i].start-start)/HOUR)+SETUP for i in ids],int)
    selected=meta.iloc[ids].copy()
    # Simultaneously initialized channels share their instrument's weight. Future records never set this count.
    weights=1/selected.groupby(["physical_id","start"]).physical_id.transform("size").to_numpy(float) if len(selected) else np.array([],float)
    return times,y,init,meta,models,ids,anchors,weights

def site_arms(models,y,anchor,init,weights,*,arm=None):
    n=len(y);origin=int(np.min(anchor))+DELAY if len(anchor) else n
    if not len(anchor) or origin>=n:
        empty={k:dict(pred=np.full((len(models),n),np.nan),query=np.zeros(n,bool),start_mask=np.zeros(n,bool),success=np.zeros(n,bool)) for k in ARMS}
        return empty,[],origin
    periods=list(range(origin,n,BLOCK))
    targets=[]; remaining=np.zeros(n,np.int64)
    for left in periods:
        right=min(n,left+BLOCK)
        slots=(~init[left:right]).astype(np.int64)
        remaining[left:right]=np.cumsum(slots[::-1])[::-1]
        targets.append(min(BUDGET*(right-left)//BLOCK,int(slots.sum())))
    out={}
    if arm in (None,"periodic"):
        query,_=fixed_site_mask(n,origin,init,phase=0)
        out["periodic"]=run_site_fixed(models,y,anchor,init,query,delay=DELAY,shared_setup=True)
    if arm in (None,"unconstrained"):
        packed=_prepare(models,y,anchor,init)
        z=_fleet_adaptive(*packed,weights,np.array(targets,np.int64),remaining,origin,BLOCK,MAX_STARTS,
                        POLICIES["risk_fixed"],240,1.25,12,DELAY,True,True)
        out["unconstrained"]=dict(zip(("pred","var","query","success","starts_per_block","start_mask","forced","chosen_lengths","candidate_scores","spent"),z))
    for a in out:
        out[a]["pred"]=np.maximum(out[a]["pred"],0)
        q=out[a]["query"]
        assert not q[:origin].any() and not (q&init).any()
        for k,left in enumerate(periods):
            assert q[left:left+BLOCK].sum()==targets[k]
    blocks=[]
    for k,left in enumerate(periods):
        right=min(n,left+BLOCK);sel=slice(left,right)
        row=dict(block_index=k,left=left,right_exclusive=right,nominal=BUDGET*(right-left)//BLOCK,
                 feasible=targets[k],free_setup_hours=int(init[sel].sum()),free_setup_ratified=int((np.isfinite(y[sel])&init[sel]).sum()))
        for arm_name,arm_output in out.items():
            q=arm_output["query"][sel];succ=arm_output["success"][sel]
            if arm_name=="periodic":
                start_count=int((q&~np.r_[False,q[:-1]]).sum())
            else:start_count=int(arm_output["starts_per_block"][k])
            assert start_count<=4
            row.update({arm_name+"_paid":int(q.sum()),arm_name+"_bookings":start_count,
                        arm_name+"_delivered_within_campaign":int((q&succ).sum())})
        blocks.append(row)
    return out,blocks,origin

def score_rows(indices,score,post,errors):
    """Macro within a device-hour, including the union of simultaneously valid channels."""
    indices=np.asarray(indices,int)
    use=score[indices]; count=use.sum(axis=0); keep=count>0
    hours=int(keep.sum())
    result=dict(hours=hours,post336_pairs=int(post[indices].any(axis=0).sum()),channel_hours=int(use.sum()))
    follows=(result["post336_pairs"]>=672 and hours>=168)
    result["evaluable"]=follows
    for arm in ARMS:
        loss=np.where(use,errors[arm][indices],0)**2
        total=float(np.sum(loss.sum(axis=0)[keep]/count[keep]))
        result[arm+"_sse"]=total
        result["rmse_"+arm]=np.sqrt(total/hours) if follows else np.nan
    result["benefit_rmse"]=result["rmse_periodic"]-result["rmse_unconstrained"]
    result["relative_benefit"]=result["benefit_rmse"]/result["rmse_periodic"] if result["rmse_periodic"]>0 else np.nan
    return result

def evaluate_site(key,g,output):
    times,y,init,meta,models,ids,anchor,weights=site_fleet(g)
    outputs,blocks,origin=site_arms(models,y,anchor,init,weights)
    n=len(times);nd=len(meta);clock=np.arange(n); truth=np.isfinite(y)
    # There is one archive row for EVERY screened channel, including commissioning failures.
    pred={a:np.full((nd,n),np.nan) for a in ARMS}; err={}
    for a in ARMS:
        pred[a][ids]=outputs[a]["pred"]
        err[a]=pred[a]-y[None,:]
    common=np.isfinite(pred["periodic"])&np.isfinite(pred["unconstrained"])&truth[None,:]
    if not np.array_equal(np.isfinite(pred["periodic"]),np.isfinite(pred["unconstrained"])):raise ValueError("Arm supports differ")
    score=np.zeros_like(common);post=np.zeros_like(common)
    for active_index,meta_index in enumerate(ids):
        anchor_i=anchor[active_index]; ready=anchor_i+DELAY
        if np.isfinite(pred["periodic"][meta_index,:ready]).any():raise AssertionError("Output before initial release")
        post[meta_index]=models[active_index]["valid"] & truth & (clock>=anchor_i)
        score[meta_index]=common[meta_index]&(clock>=ready+DEFER)
    common_fields=dict(study=key[0],site=key[1],first_hour=times[0],last_hour=times[-1],
                       operations_anchor=times[0]+origin*HOUR if len(ids) else pd.NaT)
    present=np.zeros(n,bool)
    for r in meta.itertuples():
        first=int((r.start-times[0])/HOUR); last=int((r.end-times[0])/HOUR)
        present[first:last+1]=True
    for b in blocks:
        b.update(common_fields)
        span=slice(b["left"],b["right_exclusive"])
        b["no_registered_hardware_hours"]=int((~present[span]).sum())
        for a in ARMS:
            b[a+"_paid_while_vacant"]=int((outputs[a]["query"][span] & ~present[span]).sum())
    channel=[]
    for i,r in meta.iterrows():
        channel.append({**r.to_dict(),**score_rows([i],score,post,err)})
    stays=[]
    for (_,begin),f in meta.groupby(["physical_id","start"],sort=True):
        ok=f[f.commissioning_eligible]
        r=f.iloc[0].to_dict();r.pop("deployment")
        r.update(deployments="|".join(f.deployment),n_channels=len(f),enrolled_channels=len(ok),end=f.end.max(),
                 commissioning_eligible=not ok.empty,init_pairs=int(f.init_pairs.max()),operations_anchor=common_fields["operations_anchor"])
        r["present_at_individual_ready"]=bool(r["commissioning_eligible"] and r["end"]>=r["operational_ready"])
        r["site_start_voter"]=bool(r["present_at_individual_ready"] and r["operational_ready"]==r["operations_anchor"])
        vals=score_rows(ok.index,score,post,err)
        if not r["commissioning_eligible"]:reason="fewer_than_72_commissioning_pairs"
        elif vals["post336_pairs"]<672:reason="fewer_than_672_post336_pairs"
        elif vals["hours"]<168:reason="fewer_than_168_future_scored_hours"
        else:reason=""
        r["reason"]=reason;stays.append({**r,**vals})
    slug=re.sub(r"[^A-Za-z0-9_.-]+","_",key[0]+"--"+key[1])
    slug+="-"+hashlib.sha256(repr(key).encode()).hexdigest()[:8]
    store=dict(times=times.to_numpy(dtype="datetime64[h]"),y=y,setup=init,
               instrument=meta.instrument.to_numpy(str),deployment=meta.deployment.to_numpy(str),
               physical_id=meta.physical_id.to_numpy(str),placement_start=meta.start.to_numpy(dtype="datetime64[h]"),
               operational_ready=meta.operational_ready.to_numpy(dtype="datetime64[h]"), 
               score_mask=score,common_mask=common,post336_pair_mask=post,block_origin=origin,
               commissioning_eligible=meta.commissioning_eligible.to_numpy(bool))
    for a in ARMS:
        store.update({"query_"+a:outputs[a]["query"],"booked_"+a:outputs[a]["start_mask"],"delivered_"+a:outputs[a]["success"],
                      "pred_"+a:pred[a],"error_"+a:err[a]})
    np.savez_compressed(output/"streams"/(slug+".npz"),**store)
    site_summary=dict(**common_fields,stream="streams/"+slug+".npz",channels=nd,enrolled_channels=len(ids),
                      setup_authorized_hours=int(init.sum()),setup_ratified=int((init&truth).sum()),
                      setup_delivered_within_campaign=int((init&truth&(clock+DELAY<n)).sum()),
                      blocks=len(blocks),blocks_with_shortfall=sum(b["feasible"]<b["nominal"] for b in blocks))
    voters=[r["physical_id"] for r in stays if r["site_start_voter"]]
    site_summary["n_site_start_voters"]=len(set(voters))
    site_summary["site_start_voters"]="|".join(sorted(set(voters)))
    site_summary["default_periodic_no_voters"]=not voters
    print(key,"screened channels",nd,"enrolled",len(ids),"blocks",len(blocks),flush=True)
    return channel,stays,blocks,site_summary

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--data",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path);ap.add_argument("--dev",action="store_true",
        help="Label archive-derived development analysis in provenance")
    args=ap.parse_args();g=normalized_input(pd.read_parquet(args.data))
    args.out.mkdir(exist_ok=True,parents=True);(args.out/"streams").mkdir(exist_ok=True)
    channels=[];stays=[];budgets=[];sites=[]
    for site,group in g.groupby(["study","site"],sort=True):
        cc,ss,bb,calendar=evaluate_site(site,group,args.out)
        channels.extend(cc);stays.extend(ss);budgets.extend(bb);sites.append(calendar)
    ch=pd.DataFrame(channels)
    st=pd.DataFrame(stays).sort_values(["start","site","study","instrument"])
    st["primary"]=False
    chosen=st[st.commissioning_eligible].drop_duplicates("physical_id",keep="first").index
    st.loc[chosen,"primary"]=True
    # Failed first follow-up stays retain the primary flag; later sufficient stays cannot replace them.
    st.to_csv(args.out/"targets_stay.csv",index=False);ch.to_csv(args.out/"targets_channel.csv",index=False)
    st.loc[chosen].to_csv(args.out/"targets_primary.csv",index=False)
    pd.DataFrame(sites).to_csv(args.out/"site_calendars.csv",index=False)
    pd.DataFrame(budgets).to_csv(args.out/"budget.csv",index=False)
    counts=dict(input_rows=len(g),input_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),development=args.dev,
                screened_channels=len(ch),screened_stays=len(st),screened_physical_ids=st.physical_id.nunique(),
                recommended=len(chosen),evaluable_primary=int(st.loc[chosen,"evaluable"].sum()),sites=len(sites),
                same_attempted_budget_all_blocks=True,score_mask_shared_between_arms=True)
    (args.out/"run.json").write_text(json.dumps(counts,indent=2))
    print(counts,flush=True)

if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        warnings.filterwarnings("ignore",message="Degrees of freedom <= 0")
        main()

