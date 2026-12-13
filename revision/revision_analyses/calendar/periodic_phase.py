"""Compare eight fixed phases of the original periodic baseline under 72-hour delivery."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from spacing_replay import SITES, score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    work, project = args.work.resolve(), args.project.resolve()
    if work == project or project in work.parents:
        raise ValueError("Use a work directory outside the archived project")
    inputs = work/"_input"
    names = ["scripts/fixed_schedules.py", "scripts/revision6_contract_controller.py",
             "scripts/calibration_engine.py", "scripts/site_data.py", "scripts/study_data.py",
             "datasets/no2_hourly_oob.parquet", "datasets/reference_no2_ratified.parquet", "evidence/FREEZE.json"]
    for site in SITES:
        names.append(f"results/revision6/fixed_delay_corrected/{site}_B48_periodic_d72_shared1.npz")
    for relative in names:
        path = inputs/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project/relative, path)
    os.environ["NUMBA_CACHE_DIR"] = str(work/"_compiled")
    sys.path.insert(0, str(inputs/"scripts"))
    from fixed_schedules import fixed_site_mask
    from revision6_contract_controller import run_site_fixed
    from site_data import make_site
    cfg = json.loads((inputs/"evidence/FREEZE.json").read_text())
    assert cfg["periodic_phase"] == 0
    rows = []
    for site in SITES:
        f = make_site(site, **cfg["calibrator"])
        with np.load(inputs/f"results/revision6/fixed_delay_corrected/{site}_B48_periodic_d72_shared1.npz",allow_pickle=False) as z:
            qref, ref, mask = z["query"], z["pred"], z["score_masks"]
        for k in range(8):
            phase = k/8
            q, log = fixed_site_mask(len(f["times"]),int(min(f["ready"])),f["initialization_mask"],budget=48,phase=phase)
            assert q.sum() == qref.sum() and all(r["actual"] == r["target"] and r["starts"] <= 4 for r in log)
            z = run_site_fixed(f["models"],f["y"],f["ready"],f["initialization_mask"],q,delay=72,shared_setup=True)
            x = np.maximum(z["pred"],0.)
            if k == 0:
                np.testing.assert_array_equal(q,qref)
                np.testing.assert_allclose(x,ref,equal_nan=True,rtol=2e-11,atol=2e-11)
            for inst,hours,se in score(x,f["y"],mask,f["metadata"]):
                rows.append(dict(site=site,phase=phase,instrument=inst,hours=hours,squared_error_sum=se))
    site = pd.DataFrame(rows)
    site.to_csv(work/"periodic_phase_device_site.csv",index=False)
    pooled = site.groupby(["phase","instrument"],as_index=False)[["hours","squared_error_sum"]].sum()
    pooled["rmse_ppb"] = np.sqrt(pooled.squared_error_sum/pooled.hours)
    assert pooled.groupby("phase")["hours"].sum().eq(59674).all()
    assert pooled.groupby("phase")["instrument"].nunique().eq(18).all()
    res = pooled.groupby("phase").rmse_ppb.mean().reset_index(name="instrument_mean_rmse_ppb")
    np.testing.assert_allclose(res.iloc[0,1],5.060452888471006,rtol=1e-11,atol=1e-11)
    res.to_csv(work/"periodic_phase_rmse.csv",index=False)
    print(res.to_string(index=False),flush=True)

if __name__ == "__main__":
    main()
