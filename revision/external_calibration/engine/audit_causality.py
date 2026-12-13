"""Empirical perturbation checks for the locked two-arm engine on development-only field records."""
from pathlib import Path
import argparse,json, warnings
import numpy as np
import pandas as pd
from replay import site_fleet,site_arms,normalized_input,HOUR,ARMS

def same(original,alternative,t_stop=None):
    for k in ("pred","query"):
        a,b=original[k],alternative[k]
        if t_stop is not None:a=a[...,:t_stop];b=b[...,:t_stop]
        np.testing.assert_array_equal(a,b)

def replay(d):
    t,y,i,m,models,ids,a,w=site_fleet(d)
    return (t,y,i,m,models,ids,a,w),site_arms(models,y,a,i,w)[0]

def main(data,out):
    frame=normalized_input(pd.read_parquet(data))
    site=frame.query("study=='Rouen' & site=='Rouen-QDP'").copy()
    if site.empty:raise ValueError("This audit expects the original development data")
    (times,y,init,meta,models,ids,anc,w),base=replay(site)
    recap={"study":"Rouen","site":"Rouen-QDP"}
    for arm in ARMS:
        z=base[arm]; q=z["query"]
        unseen=~(q|init)
        modified=y.copy()
        # Alter both the availability flag and the value of unrequested references.
        modified[unseen]=np.where(np.isfinite(y[unseen]),np.nan,1.e8)
        masked=site_arms(models,modified,anc,init,w,arm=arm)[0][arm]
        same(z,masked)
        def event_probe(u,kind):
            new_y=y.copy(); new_y[u]+=80.
            changing=site_arms(models,new_y,anc,init,w,arm=arm)[0][arm]
            same(z,changing,u+73)
            delta=abs(z["pred"]-changing["pred"])
            observed=np.flatnonzero((np.isfinite(delta)&(delta>1.e-10)).any(axis=0))
            if not len(observed) or observed[0]<u+73:raise AssertionError("Unexpected impulse response")
            return {"kind":kind,"event":int(u),"release_after_issued_hour":int(u+72),"first_changed_output":int(observed[0])}
        active=np.stack([v["valid"] for v in models]) & (np.arange(len(y))[None,:]>=anc[:,None])
        paid=np.flatnonzero(q & np.isfinite(y) & active.any(axis=0))
        shared=np.flatnonzero(init & np.isfinite(y) & active.any(axis=0))
        recap[arm]={"masked_hidden_hours":int(unseen.sum()),"all_masks_and_predictions_identical":True,
                    "purchased":event_probe(paid[0],"paid"),"later_device_commissioning":event_probe(shared[0],"free")}
    # Perturb later admissions, future sensor values and reference observations under a fixed known permit schedule.
    cutoff=int(anc.min()+72+120); after=site.time>times[cutoff]
    changed=site.copy()
    for col in ("x","T","RH"):
        mask=after & changed[col].notna()
        changed.loc[mask,col]=changed.loc[mask,col]*(-.05)+35.
    # Same reference perturbation for all channels at one time, retaining site agreement.
    altered=after&changed.y.notna()
    changed.loc[altered,"y"]=changed.loc[altered,"y"]*3+17.
    (tc,yc,ic,mc,modelc,idc,anc_c,wc),future=replay(changed)
    for arm in ARMS:same(base[arm],future[arm],cutoff+1)
    changed_qual=site.copy()
    later=changed_qual.deployment_start>times[cutoff]
    if not later.any():raise AssertionError("No genuinely later entrants for test")
    changed_qual.loc[later,"x"]=np.nan
    (_,_,ic,mc,_,idc,_,_),less=replay(changed_qual)
    np.testing.assert_array_equal(ic,init)
    if not len(idc)<len(ids):raise AssertionError("No change in later enrollment")
    first=[j for j,x in enumerate(ids) if x in set(idc)]
    for arm in ARMS:
        np.testing.assert_array_equal(base[arm]["query"][:cutoff+1],less[arm]["query"][:cutoff+1])
        np.testing.assert_array_equal(base[arm]["pred"][first,:cutoff+1],less[arm]["pred"][:,:cutoff+1])
    recap.update(future_inputs_labels_changed_after_hour=cutoff,untouched_prefix_hours=cutoff+1,
                 new_future_entrants_removed=int(len(ids)-len(idc)),queries_and_predictions_through_cutoff_identical=True)
    out.write_text(json.dumps(recap,indent=2))
    print(json.dumps(recap,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=RuntimeWarning)
        main(args.data,args.out)

