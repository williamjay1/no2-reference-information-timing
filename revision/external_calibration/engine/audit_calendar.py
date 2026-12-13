"""Verify that the deterministic saturation correction changes only an originally infeasible block."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from packed_replay import certified_phase_zero,archived_phase_zero
def audit(data,sites):
    d=pd.read_parquet(data,columns=["study","site","instrument","deployment","time"])
    d["time"]=pd.to_datetime(d.time,utc=True).dt.tz_localize(None)
    d=d.groupby(["study","site","instrument","deployment"]).time.agg(["min","max"]).reset_index()
    anchors=pd.read_csv(sites); origin_col="site_start" if "site_start" in anchors else "operations_anchor"
    anchors[origin_col]=pd.to_datetime(anchors[origin_col],utc=True).dt.tz_localize(None)
    H=pd.Timedelta(hours=1); rows=[]
    for (study,site),g in d.groupby(["study","site"]):
        original_start=g["min"].min();n=int((g["max"].max()-original_start)/H)+1
        a=anchors[(anchors.study==study)&(anchors.site==site)]
        if a.empty or a.iloc[0][origin_col] is pd.NaT:continue
        origin=int((a.iloc[0][origin_col]-original_start)/H)
        setup=np.zeros(n,bool)
        for r in g.itertuples():
            l=int((r.min-original_start)/H);end=int((r.max-original_start)/H)+1
            setup[l:min(end,l+336)]=True
        new,ledger=certified_phase_zero(n,origin,setup,phase=0)
        for b,l in enumerate(range(origin,n,672)):
            end=min(n,l+672);sl=setup[l:end];k=end-l;available=~sl
            match=False
            try:
                old,_=archived_phase_zero(k,0,sl,phase=0)
            except RuntimeError:
                assert min(48*k//672,int(available.sum()))==available.sum()
                np.testing.assert_array_equal(new[l:end],available)
                assert (available&~np.r_[False,available[:-1]]).sum()<=4
                status="original packing failed; unique feasible hours grouped"
            else:
                np.testing.assert_array_equal(old,new[l:end]);status="unchanged";match=True
            rows.append(dict(study=study,site=site,block=b,start=original_start+l*H,end_exclusive=original_start+end*H,
                         duration=k,nominal=48*k//672,feasible=min(48*k//672,int(available.sum())),
                         free_setup_hours=int(sl.sum()),identical_to_original_mask=match,status=status))
    return pd.DataFrame(rows)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",nargs=2,action="append",required=True,metavar=("HOURLY","ANCHOR_TABLE"))
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    z=pd.concat([audit(i,j) for i,j in a.input],ignore_index=True);z.to_csv(a.out,index=False)
    print(z.groupby(["study","status"]).size().to_string())

