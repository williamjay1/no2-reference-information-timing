"""Cross-check external endpoint selection, signed paired errors, votes and costs from saved field streams."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
def run(root):
    summary={}
    for tag in ("west","eu"):
        base=root/"engine"/("test_"+tag); key=["study","site","physical_id","start"]
        first=pd.read_csv(base/"targets_primary.csv",parse_dates=["start"]);stays=pd.read_csv(base/"targets_stay.csv",parse_dates=["start"])
        pred_path=root/"validation"/("west_registered_predictions.csv" if tag=="west" else "eu_predictions.csv")
        forecasts=pd.read_csv(pred_path,parse_dates=["start"])
        def keys(frame):
            return set(frame[key].itertuples(index=False,name=None))
        expected=stays[stays.commissioning_eligible].sort_values(["start","site","study"]).drop_duplicates("physical_id")
        assert keys(first)==keys(expected)==keys(forecasts[forecasts.is_primary])
        calendars=pd.read_csv(base/"site_calendars.csv")
        votes=pd.read_csv(root/"validation"/(tag+"_vote.csv"))
        audit=calendars.merge(votes,on=["study","site"],how="left")
        assert np.array_equal(audit.n_site_start_voters,audit.ready_on_site.fillna(0))
        N=0
        for c in calendars.itertuples():
            subset=first[(first.study==c.study)&(first.site==c.site)]
            with np.load(base/c.stream) as data:
                t=data["times"];y=data["y"]
                for d in subset.itertuples():
                    start=np.datetime64(d.start,"h"); ids=(data["physical_id"]==d.physical_id)&(data["placement_start"]==start)&data["commissioning_eligible"]
                    predictions=[data["pred_"+j][ids] for j in ("periodic","unconstrained")]
                    masks=[np.isfinite(p)&np.isfinite(y)&(t[None,:]>=start+np.timedelta64(576,"h")) for p in predictions]
                    np.testing.assert_array_equal(masks[0],masks[1]);np.testing.assert_array_equal(masks[0],data["score_mask"][ids])
                    count=masks[0].sum(axis=0); keep=count>0
                    assert keep.sum()==d.hours and d.evaluable==(d.hours>=168 and d.post336_pairs>=672)
                    if not d.evaluable:
                        assert pd.isna(d.rmse_periodic) and pd.isna(d.rmse_unconstrained)
                        continue
                    N+=1
                    for p,name in zip(predictions,("periodic","unconstrained")):
                        loss=np.where(masks[0],(p-y[None,:])**2,0)
                        rms=np.sqrt((loss[:,keep].sum(axis=0)/count[keep]).mean())
                        np.testing.assert_allclose(rms,getattr(d,"rmse_"+name),rtol=1.e-13,atol=1.e-13)
        b=pd.read_csv(base/"budget.csv")
        assert (b.periodic_paid==b.feasible).all() and (b.unconstrained_paid==b.feasible).all()
        assert b.periodic_bookings.max()<=4 and b.unconstrained_bookings.max()<=4
        summary[tag]=dict(forecasts=len(first),scored=N,sites=len(calendars),blocks=len(b),budget_each=int(b.feasible.sum()),
          periodic_paid_vacant=int(b.periodic_paid_while_vacant.sum()),unconstrained_paid_vacant=int(b.unconstrained_paid_while_vacant.sum()))
    print(json.dumps(summary,indent=2));return summary
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("project",type=Path);ap.add_argument("--write",type=Path)
    args=ap.parse_args();result=run(args.project)
    if args.write:args.write.write_text(json.dumps(result,indent=2),encoding="utf8")

