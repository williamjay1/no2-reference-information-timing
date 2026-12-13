"""Reconstruct elapsed and spendable unrequested-hour gaps and verify the 24 h bound."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def measures(mask,setup,origin):
    hours=np.flatnonzero(mask)
    assert len(hours)>0 and hours[0]>=origin
    eligible_cum=np.r_[0,np.cumsum(~setup)]
    elapsed=np.diff(hours)-1
    spendable=eligible_cum[hours[1:]]-eligible_cum[hours[:-1]+1]
    # Positive elapsed gaps separate paid episodes. Use the same episode pairs for both metrics.
    ix=elapsed>0
    return dict(episodes=int(ix.sum()+1),internal_max=int(elapsed.max()),
                internal_p95=float(np.percentile(elapsed[ix],95)) if ix.any() else 0.,
                internal_spendable_max=int(spendable.max()),
                internal_spendable_p95=float(np.percentile(spendable[ix],95)) if ix.any() else 0.,
                initial_wait=int(hours[0]-origin),terminal_wait=int(len(mask)-1-hours[-1]))


def audit(archive,transfer,out):
    wd=pd.read_csv(out/"windows.csv")
    audited=[]
    gaps=[]
    for (cohort,site),allwindows in wd.groupby(["cohort","site"]):
        windows=allwindows[allwindows.method=="bounded"].sort_values("nominal_start_index")
        s=windows.nominal_start_index.to_numpy(); w=windows.width.to_numpy(); delta=windows.chosen_shift.to_numpy()
        if cohort=="original":
            z=np.load(archive/"results/revision6/fixed_delay_corrected"/f"{site}_B48_periodic_d72_shared1.npz")
        else:
            z=np.load(transfer/f"{site}_periodic.npz")
        setup=z["initmask"]
        z.close()
        # All eligible site timelines start at the earliest enrolled deployment or before it.
        # Derive first readiness from the start of the known external commissioning calendar.
        origin=int(np.flatnonzero(setup)[0]+336)
        ec=np.r_[0,np.cumsum(~setup)]
        def record(a,b,label,shifted_a,shifted_b):
            before=b-a;after=shifted_b-shifted_a
            eb=ec[b]-ec[a];ea=ec[shifted_b]-ec[shifted_a]
            assert after>=0 and before>=0 and ea>=0 and eb>=0
            assert abs(after-before)<=24 and abs(ea-eb)<=24
            return dict(cohort=cohort,site=site,kind=label,periodic_elapsed=before,bounded_elapsed=after,
                        delta_elapsed=after-before,periodic_spendable=eb,bounded_spendable=ea,delta_spendable=ea-eb)
        gaps.append(record(origin,s[0],"initial",origin,s[0]+delta[0]))
        for i in range(len(s)-1):
            gaps.append(record(s[i]+w[i],s[i+1],"between_reserved_windows",s[i]+w[i]+delta[i],s[i+1]+delta[i+1]))
        gaps.append(record(s[-1]+w[-1],len(setup),"terminal",s[-1]+w[-1]+delta[-1],len(setup)))
        for method in ("periodic","bounded","unconstrained","half_day","blind"):
            with np.load(out/f"{cohort}_{site}_{method}.npz") as run:
                paid=run["query"]
            vals=measures(paid,setup,origin)
            accessible=(paid | setup).copy()
            accessible[:origin]=False
            available=measures(accessible,np.zeros(len(setup),bool),origin)
            audited.append(dict(cohort=cohort,site=site,method=method,**vals,
                                max_gap_including_shared_setup=available["internal_max"],
                                p95_gap_including_shared_setup=available["internal_p95"]))
    npair=pd.DataFrame(gaps)
    npair.to_csv(out/"paired_gaps.csv",index=False)
    siteg=pd.DataFrame(audited)
    siteg.to_csv(out/"site_gap_summary.csv",index=False)
    print(siteg[siteg.method.isin(["periodic","bounded","unconstrained"])].to_string(index=False))
    print(npair[npair.kind=="between_reserved_windows"].groupby(["cohort","site"])[["delta_elapsed","delta_spendable"]].agg(["count","min","max"]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--transfer-results",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();audit(a.archive,a.transfer_results,a.out)
