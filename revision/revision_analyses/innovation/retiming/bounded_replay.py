"""Budget-exact coverage-constrained rescheduling under shared delayed access."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd


METHODS=("periodic","unconstrained","bounded","half_day","blind")
OFFSETS=np.array([0,6,12,18,24])
SEED=20261127


def reservations(mask,setup,origin):
    positions=[]
    widths=[]
    block_ends=[]
    for left in range(origin,len(mask),672):
        right=min(left+672,len(mask))
        starts=np.flatnonzero(mask[left:right] & ~np.r_[False,mask[left:right-1]])+left
        ends=np.flatnonzero(mask[left:right] & ~np.r_[mask[left+1:right],False])+left+1
        assert len(starts)==len(ends)<=4
        assert (ends-starts).sum()==mask[left:right].sum()
        for k,(s,e) in enumerate(zip(starts,ends)):
            positions.append(s)
            widths.append(e-s)
            block_ends.append(starts[k+1]-1 if k+1<len(starts) else right)
    pos=np.array(positions,dtype=int)
    widths=np.array(widths,dtype=int)
    legal=np.array([[s+d+w<=fence and not setup[s+d:s+d+w].any() for d in OFFSETS]
                    for s,w,fence in zip(pos,widths,block_ends)], dtype=bool)
    assert legal[:,0].all()
    return pos,widths,legal


def compose(n,starts,lengths,selected):
    q=np.zeros(n,bool)
    for s,w,offset in zip(starts,lengths,selected):
        assert not q[s+offset:s+offset+w].any()
        q[s+offset:s+offset+w]=True
    return q


def reference_stream(args,cohort,site,method):
    if cohort=="original":
        name="aware_retained" if method=="unconstrained" else "periodic"
        p=args.archive/"results/revision6/fixed_delay_corrected"/f"{site}_B48_{name}_d72_shared1.npz"
        mask="score_masks"
    else:
        name="retained" if method=="unconstrained" else "periodic"
        p=args.transfer_results/f"{site}_{name}.npz"
        mask="common_mask"
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in ["pred","query","times","initmask","y"]} | {"support":z[mask]}


def run(args):
    from fixed_schedules import fixed_site_mask
    from site_data import make_site
    from revision6_contract_controller import _prepare, run_site_fixed
    from selector_core import choose_calendar
    from statistical_analysis import Run,validate_run,build_site_bundle,metric_tables,paired_calendar_bootstrap

    cfg=json.loads((args.archive/"evidence/FREEZE.json").read_text())["calibrator"]
    window_rows,block_rows,site_log=[],[],[]
    metric_frames,contrast_rows=[],[]
    for ci,(cohort,sites) in enumerate((("original",("Manchester","London","York")),("transfer",("London","York")))):
        bundles=[]
        for si,site in enumerate(sites):
            start_time=time.perf_counter()
            print(f"Run {cohort} {site}",flush=True)
            fleet=make_site(site,stage="test" if ci==0 else "development",**cfg)
            models=fleet["models"]
            y,ready,setup=fleet["y"],fleet["ready"],fleet["initialization_mask"]
            origin=int(ready.min())
            nominal,_=fixed_site_mask(len(y),origin,setup,budget=48,phase=0)
            starts,widths,legal=reservations(nominal,setup,origin)
            phi,valid,ready,ms,P,Fs,Qs,rs,y,setup=_prepare(models,y,ready,setup)
            weights=np.array([m["weight"] for m in models])
            bounded,chosen,scores=choose_calendar(phi,valid,ready,P,Fs,Qs,rs,weights,np.isfinite(y),
                                                  setup,nominal,starts,widths,legal,240,72)
            assert np.array_equal(bounded,compose(len(y),starts,widths,chosen))
            rng=np.random.default_rng(np.random.SeedSequence([SEED,ci,si]))
            half=np.array([OFFSETS[row][np.argmin(abs(OFFSETS[row]-12))] for row in legal])
            blind=np.array([rng.choice(OFFSETS[row]) for row in legal])
            shift_lookup={"periodic":np.zeros(len(starts),int),"bounded":chosen,"half_day":half,"blind":blind}
            for method,delays in shift_lookup.items():
                for i,(s,L,d) in enumerate(zip(starts,widths,delays)):
                    assert d in OFFSETS[legal[i]]
                    window_rows.append(dict(cohort=cohort,site=site,method=method,block=(s-origin)//672,
                                            nominal_start=fleet["times"][s],nominal_start_index=s,width=L,
                                            chosen_shift=d,actual_start=fleet["times"][s+d],
                                            options=" ".join(map(str,OFFSETS[legal[i]])),
                                            **{f"variance_gain_at_{off}h":scores[i,k] if method=="bounded" else np.nan
                                               for k,off in enumerate(OFFSETS)}))
            common=fleet["score_masks"] & (np.arange(len(y))[None,:]>=ready[:,None]+168)
            refs={m:reference_stream(args,cohort,site,m) for m in ("periodic","unconstrained")}
            assert np.array_equal(nominal,refs["periodic"]["query"])
            runs={}
            for m in METHODS:
                if m=="unconstrained":
                    q=refs[m]["query"]
                    pred=refs[m]["pred"]
                else:
                    q=compose(len(y),starts,widths,shift_lookup[m])
                    assert not (q&setup).any()
                    result=run_site_fixed(models,y,ready,setup,q,delay=72,shared_setup=True)
                    pred=np.maximum(result["pred"],0)
                if m in refs:
                    ref=refs[m]
                    np.testing.assert_array_equal(setup,ref["initmask"])
                    np.testing.assert_array_equal(common,ref["support"])
                    np.testing.assert_array_equal(y,ref["y"])
                    np.testing.assert_array_equal(pd.to_datetime(ref["times"]).values,fleet["times"].values)
                    np.testing.assert_allclose(pred,ref["pred"],rtol=0,atol=1e-11)
                for l in range(origin,len(y),672):
                    r=min(l+672,len(y))
                    attempted=int(q[l:r].sum())
                    target=int(nominal[l:r].sum())
                    assert attempted==target
                    episodes=int((q[l:r]&~np.r_[False,q[l:r-1]]).sum())
                    if m!="unconstrained":
                        assert episodes==int((nominal[l:r]&~np.r_[False,nominal[l:r-1]]).sum())<=4
                    block_rows.append(dict(cohort=cohort,site=site,method=m,block=(l-origin)//672,
                                           quota=target,attempted=attempted,paid_runs=episodes,
                                           setup_overlap=int((q[l:r]&setup[l:r]).sum())))
                rr=Run(site=site,budget=48,method=m,pred=pred,y=y,times=fleet["times"],
                       score_masks=common,query=q,initmask=setup,metadata=fleet["metadata"])
                validate_run(rr)
                runs[m]=rr
                np.savez_compressed(args.out/f"{cohort}_{site}_{m}.npz",pred=pred,query=q,
                                    times=fleet["times"].to_numpy(dtype="datetime64[h]"),y=y,common_mask=common,
                                    instruments=np.asarray([x["instrument"] for x in fleet["metadata"]]))
            bundles.append(build_site_bundle(runs,methods=METHODS))
            site_log.append(dict(cohort=cohort,site=site,windows=len(starts),moved=(chosen>0).sum(),
                                 offered_choice=(legal.sum(axis=1)>1).sum(),paid_hours=nominal.sum(),
                                 bounded_mean_shift=chosen.mean(),maximum_shift=chosen.max(),runtime_seconds=time.perf_counter()-start_time))
        tables=metric_tables(bundles)
        for name in ("aggregate_metrics","site_metrics","instrument_metrics"):
            table=tables[name].copy();table["cohort"]=cohort
            metric_frames.append((name,table))
        boot=paired_calendar_bootstrap(bundles,n_replicates=1000,block_days=7,seed=SEED)
        assert boot["diagnostics"]["accepted_replicates"]==1000
        contrasts = [("bounded", name) for name in ("periodic", "unconstrained", "half_day", "blind")]
        contrasts.extend([("unconstrained", "half_day"), ("half_day", "periodic")])
        for method, comp in contrasts:
            loc, j = METHODS.index(method), METHODS.index(comp)
            d = boot["primary"][:, loc] - boot["primary"][:, j]
            low, high = np.quantile(d, [.025, .975])
            contrast_rows.append(dict(cohort=cohort, comparison=f"{method}_minus_{comp}",
                                      difference=boot["observed_primary"][loc] - boot["observed_primary"][j],
                                      lower=low, upper=high, paired_draws=len(d)))
        pd.DataFrame(window_rows).to_csv(args.out/"windows.csv",index=False)
        pd.DataFrame(block_rows).to_csv(args.out/"budget_blocks.csv",index=False)
        pd.DataFrame(site_log).to_csv(args.out/"calendar_summary.csv",index=False)
        pd.DataFrame(contrast_rows).to_csv(args.out/"paired_contrasts.csv",index=False)
        for name in ("aggregate_metrics","site_metrics","instrument_metrics"):
            merged=pd.concat([f for n,f in metric_frames if n==name],ignore_index=True)
            merged.to_csv(args.out/f"{name}.csv",index=False)
        print(tables["aggregate_metrics"][["method","macro_instrument_rmse"]].to_string(index=False),flush=True)
        print(contrast_rows[-6:],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--transfer-results",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(args.archive.resolve()/"scripts"))
    os.environ.setdefault("NUMBA_CACHE_DIR",str(args.out.resolve()/"numba_cache"))
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        warnings.filterwarnings("ignore",message="Degrees of freedom <= 0 for slice")
        run(args)
