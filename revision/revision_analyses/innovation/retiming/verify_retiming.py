"""Independent Gaussian-conditioning, no-lookahead and numerical outcome verification."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def verify_gaussian():
    from selector_core import score_offsets,choose_calendar
    n=160; t=80; lag=3; H=28; width=2; anchor=t-lag
    phi=np.ones((1,n,1)); valid=np.ones((1,n),bool); ready=np.array([0])
    P=np.array([[[1.1,0.],[0.,0.]]]); F=np.array([[.92,1.]])
    Q=np.array([[.15,0.]]); R=np.array([.3]); weights=np.ones(1)
    setup=np.zeros(n,bool);setup[[anchor-1,anchor,t+7]]=True
    nominal=np.zeros(n,bool);nominal[t:t+width]=True;nominal[t+13:t+15]=True
    query=np.zeros(n,bool);query[t-2:t]=True
    offsets=np.array([0,6])
    inputs=(phi,valid,ready,P,F,Q,R,weights,setup,query,nominal,t,width,offsets,H,lag)
    computed=score_offsets(*inputs)
    # Construct unconditional joint covariance of all latent scalar events from
    # the conditional initial anchor. Solve each joint measurement problem from scratch.
    cov=np.zeros((H+lag+1,H+lag+1));cov[0,0]=1.1
    for k in range(1,len(cov)):
        cov[k,:k]=.92*cov[k-1,:k];cov[:k,k]=cov[k,:k]
        cov[k,k]=.92**2*cov[k-1,k-1]+.15
    base=np.r_[anchor,t-2,t-1,t+7,t+13,t+14]
    def conditional_variance(output,events):
        observed=events[events+lag<output]-anchor
        out=output-anchor
        if not len(observed):return cov[out,out]
        cross=cov[out,observed]
        return cov[out,out]-cross@np.linalg.solve(cov[np.ix_(observed,observed)]+.3*np.eye(len(observed)),cross)
    expected=[np.mean([conditional_variance(out,base)-conditional_variance(out,np.unique(np.r_[base,t+d:t+d+width]))
                       for out in range(t+1,t+H+1)]) for d in offsets]
    np.testing.assert_allclose(computed,expected,rtol=1e-10,atol=1e-12)
    rng=np.random.default_rng(32)
    # Unknown future sensor readings cannot change the current decision-time score.
    x2=phi.copy();x2[:,t+1:]=rng.normal(size=x2[:,t+1:].shape)
    valid2=valid.copy();valid2[:,t+1:]=False
    np.testing.assert_array_equal(score_offsets(x2,valid2,*inputs[2:]),computed)
    legal=np.array([[True,True,True,True,True]])
    starts=np.array([t]); widths=np.array([width])
    available=np.ones(n,bool)
    output=choose_calendar(phi,valid,ready,P,F,Q,R,weights,available,setup,nominal,starts,widths,legal,H,lag)
    later_missing=available.copy();later_missing[t-lag:]=False
    other=choose_calendar(x2,valid2,ready,P,F,Q,R,weights,later_missing,setup,nominal,starts,widths,legal,H,lag)
    for a,b in zip(output,other): np.testing.assert_array_equal(a,b)
    # A missing, previously authorized release one hour earlier CAN affect the score.
    earlier = available.copy(); earlier[t-lag-1] = False
    changed = choose_calendar(phi,valid,ready,P,F,Q,R,weights,earlier,setup,nominal,starts,widths,legal,H,lag)
    assert np.nanmax(abs(output[2]-changed[2])) > 1e-7
    print("Independent direct Gaussian conditional-variance computation and release-order/future-feature perturbation passed.")


def verify_outcomes(out):
    tab=pd.read_csv(out/"instrument_metrics.csv")
    pivot=tab.pivot_table(index=["cohort","sites","instrument"],columns="method",values="rmse")
    for (cohort,site),group in pivot.groupby(level=["cohort","sites"]):
        for method in group.columns:
            with np.load(out/f"{cohort}_{site}_{method}.npz") as z:
                ids=z["instruments"]; m=z["common_mask"]; pred=z["pred"]; y=z["y"]
                for (_,_,ident),row in group.iterrows():
                    s=ids==ident
                    nchan=m[s].sum(axis=0);observed=nchan>0
                    x=np.where(m[s],(pred[s]-y)**2,0).sum(axis=0)
                    rmse=np.sqrt(np.mean(x[observed]/nchan[observed]))
                    np.testing.assert_allclose(row[method],rmse,rtol=0,atol=1e-11)
    print("All 120 device-by-policy RMSEs reproduced independently.")
    for cohort,f in pivot.groupby(level="cohort"):
        print(cohort,len(f),"better under bounded vs periodic =",int((f.bounded<f.periodic).sum()))
    print("Site metrics:"); print(pd.read_csv(out/"site_metrics.csv").pivot(index=["cohort","site"],columns="method",values="macro_instrument_rmse").round(3))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();sys.dont_write_bytecode=True
    sys.path.insert(0,str(a.archive.resolve()/"scripts"))
    os.environ.setdefault("NUMBA_CACHE_DIR",str(a.out.resolve()/"numba_cache"))
    verify_gaussian();verify_outcomes(a.out)
