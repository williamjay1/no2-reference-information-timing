"""Causal reruns of bounded rescheduling under the archived random release events."""
import argparse
import os
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd


def run(args):
    import json
    from site_data import make_site
    from fixed_schedules import fixed_site_mask
    from revision6_contract_controller import _prepare
    from revision6_online_delivery import potential_schedule
    from revision6_random_delivery import replay
    from bounded_replay import reservations, compose, OFFSETS
    from selector_core import choose_calendar
    from statistical_analysis import Run,build_site_bundle,metric_tables,validate_run
    from stress_core import decide

    seeds=(610001,610002,610003)
    methods=("periodic","instantaneous","unconstrained","bounded","half_day","blind")
    bundles={seed:[] for seed in seeds}
    detail=[]; calendar=[];quality=[]
    cfg=json.loads((args.archive/"evidence/FREEZE.json").read_text())["calibrator"]
    for si,site in enumerate(("Manchester","London","York")):
        print("Stress:",site,flush=True)
        f=make_site(site,**cfg)
        m,y,ready,setup=f["models"],f["y"],f["ready"],f["initialization_mask"]
        phi,valid,ready,ms,P0,Fs,Qs,R,y,setup=_prepare(m,y,ready,setup)
        weights=np.array([z["weight"] for z in m]);n=len(y)
        nominal,_=fixed_site_mask(n,int(ready.min()),setup,budget=48,phase=0.)
        starts,widths,legal=reservations(nominal,setup,int(ready.min()))
        feature_inputs=(phi,valid,ready,P0,Fs,Qs,R,weights)
        gate=168;assumed=72;horizon=240
        vals=np.isfinite(y)
        common=f["score_masks"]&(np.arange(n)[None,:]>=ready[:,None]+gate)
        # Same fixed contract, identical release order, original fit availability.
        event_order,release_offsets=potential_schedule(np.full(n,72,np.int64))
        fixed=choose_calendar(*feature_inputs,vals,setup,nominal,starts,widths,legal,horizon,72)
        same=decide(*feature_inputs,vals,setup,nominal,starts,widths,legal,event_order,release_offsets,
                    horizon,assumed,72)
        for i in (0,1):np.testing.assert_array_equal(fixed[i],same[i])
        np.testing.assert_allclose(fixed[2],same[2],rtol=1e-9,atol=1e-10,equal_nan=True)
        with np.load(args.fixed_results/f"original_{site}_bounded.npz") as z:
            np.testing.assert_array_equal(fixed[0],z["query"])
        half=np.array([OFFSETS[row][np.argmin(abs(OFFSETS[row]-12))] for row in legal])
        rng=np.random.default_rng(np.random.SeedSequence([20261127,0,si]))
        blind=np.array([rng.choice(OFFSETS[row]) for row in legal])
        for seed in seeds:
            delays=np.random.default_rng(np.random.SeedSequence([seed,si])).choice(
                np.array([0,24,72,168]),size=n,p=[.20,.20,.35,.25])
            event_order,release_offsets=potential_schedule(delays)
            q,shifts,scores=decide(*feature_inputs,vals,setup,nominal,starts,widths,legal,
                                   event_order,release_offsets,horizon,assumed,gate)
            assert np.array_equal(compose(n,starts,widths,shifts),q)
            assert np.all(np.abs(np.diff(shifts))<=24)
            assert np.all((shifts>=0)&(shifts<=24))
            if seed==seeds[0]:
                # Any alteration at/after this release cutoff is still hidden at the decision.
                cut=int(starts[len(starts)//2]); choose_before=starts<=cut
                arrivals=np.arange(n)+delays
                future=arrivals>=cut
                delays2=delays.copy()
                # Reschedule still-hidden events without moving their release to before cut.
                remaining=168-delays[future]
                delays2[future]=delays[future]+remaining
                changed_exists=vals.copy(); changed_exists[future]=~changed_exists[future]
                changed_phi=phi.copy();changed_phi[:,cut+1:]=17.
                order2,off2=potential_schedule(delays2)
                changed=decide(changed_phi,*feature_inputs[1:],changed_exists,setup,nominal,starts,widths,legal,
                               order2,off2,horizon,assumed,gate)
                np.testing.assert_array_equal(changed[1][choose_before],shifts[choose_before])
                np.testing.assert_array_equal(changed[2][choose_before],scores[choose_before])
                # Failures/successes at unauthorized events cannot be observed.
                masked=vals.copy(); masked[~(q|setup)]=~masked[~(q|setup)]
                never=decide(*feature_inputs,masked,setup,nominal,starts,widths,legal,event_order,release_offsets,
                             horizon,assumed,gate)
                np.testing.assert_array_equal(never[0],q)
                np.testing.assert_array_equal(never[2],scores)
            comp={"periodic":("periodic",nominal),"instantaneous":("original_online",None),
                  "unconstrained":("aware_online",None),"bounded":(None,q),
                  "half_day":(None,compose(n,starts,widths,half)),"blind":(None,compose(n,starts,widths,blind))}
            runs={}
            for meth in methods:
                archive_name,paid=comp[meth]
                if archive_name is not None:
                    path=args.archive/"results/revision6/online_delivery_corrected"/f"{site}_B48_{archive_name}_random{seed}.npz"
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["event_delay"],delays);np.testing.assert_array_equal(z["score_masks"],common)
                        np.testing.assert_array_equal(z["y"],y);np.testing.assert_array_equal(z["initmask"],setup)
                        if paid is not None:np.testing.assert_array_equal(z["query"],paid)
                        else:paid=z["query"]
                        expected=z["pred"]
                if meth not in ("instantaneous","unconstrained"):
                    est=replay(m,y,ready,setup,paid,delays)
                    pred=np.maximum(est["pred"],0)
                    pred[np.arange(n)[None,:]<ready[:,None]+gate]=np.nan
                    if meth=="periodic":
                        np.testing.assert_allclose(pred[common],expected[common],rtol=0,atol=1e-11)
                else:pred=expected
                assert not (paid&setup).any()
                for left in range(int(ready.min()),n,672):
                    right=min(n,left+672)
                    assert int(paid[left:right].sum())==int(nominal[left:right].sum())
                rr=Run(site=site,budget=48,method=meth,pred=pred,y=y,times=f["times"],score_masks=common,
                       query=paid,initmask=setup,metadata=f["metadata"]);validate_run(rr);runs[meth]=rr
                if meth=="bounded":
                    np.savez_compressed(args.out/f"{site}_bounded_random{seed}.npz",pred=pred,query=paid,
                                        times=f["times"].to_numpy(dtype="datetime64[h]"),y=y,common_mask=common,
                                        instruments=np.asarray([r["instrument"] for r in f["metadata"]]),event_delay=delays)
            bundles[seed].append(build_site_bundle(runs,methods=methods))
            calendar.append(dict(site=site,seed=seed,windows=len(shifts),moved=(shifts>0).sum(),
                                 paid_hours=int(q.sum()),max_shift=int(shifts.max()),
                                 fixed_bounded_paid_jaccard=(q&fixed[0]).sum()/(q|fixed[0]).sum()))
            for i,s in enumerate(starts):
                detail.append(dict(site=site,seed=seed,nominal_start=f["times"][s],width=widths[i],shift=int(shifts[i]),
                                   **{f"gain_{off}":scores[i,j] for j,off in enumerate(OFFSETS)}))
        quality.append(dict(site=site,constant72_calendar_exact=True,maximum_finite_score_discrepancy=float(np.nanmax(abs(fixed[2]-same[2]))),
                            periodic_reproduced_all_three_seeds=True,hidden_release_and_feature_prefix_check=True,
                            unauthorized_event_mechanism_invariance=True))
    frames={}
    for seed in seeds:
        for name,frame in metric_tables(bundles[seed]).items():
            if name in ("aggregate_metrics","instrument_metrics","site_metrics"):
                frames.setdefault(name,[]).append(frame.assign(seed=seed))
    for name,rows in frames.items():pd.concat(rows).to_csv(args.out/f"{name}.csv",index=False)
    pd.DataFrame(detail).to_csv(args.out/"bookings.csv",index=False)
    pd.DataFrame(calendar).to_csv(args.out/"calendar_summary.csv",index=False)
    pd.DataFrame(quality).to_csv(args.out/"qa.csv",index=False)
    agg=pd.concat(frames["aggregate_metrics"]).pivot(index="seed",columns="method",values="macro_instrument_rmse")
    agg.loc["mean"]=agg.mean(axis=0)
    agg.to_csv(args.out/"seed_summary.csv");print(agg.to_string(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--fixed-results",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(args.archive.resolve()/"scripts"))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    os.environ.setdefault("NUMBA_CACHE_DIR",str(args.out.resolve()/"numba_cache"))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        warnings.filterwarnings("ignore",message="Degrees of freedom <= 0 for slice")
        run(args)
