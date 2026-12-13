"""Replay previously unscored 2020 London/York records with archived v1.0.0 code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

METHODS = ("periodic", "original", "retained")
SITES = ("London", "York")
SCRIPTS = ("study_data.py", "site_data.py", "fixed_schedules.py", "calibration_engine.py",
           "revision6_contract_controller.py", "statistical_analysis.py")
DATA = ("no2_hourly_oob.parquet", "reference_no2_ratified.parquet")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(src, work):
    """Place an unmodified working copy of all modeling inputs and code on the work drive."""
    source_hashes = {}
    for section, names in (("scripts", SCRIPTS), ("datasets", DATA)):
        destination = work / section
        destination.mkdir(parents=True, exist_ok=True)
        for name in names:
            source = src / section / name
            target = destination / name
            if not target.exists():
                shutil.copyfile(source, target)
            assert sha(source) == sha(target)
            source_hashes[f"{section}/{name}"] = sha(target)
    sys.path.insert(0, str(work / "scripts"))
    os.environ["NUMBA_CACHE_DIR"] = str(work / "numba")
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    return source_hashes

def run(src, out):
    from site_data import make_site
    from study_data import read_data
    from fixed_schedules import fixed_site_mask
    from revision6_contract_controller import run_site, run_site_fixed
    from statistical_analysis import Run, validate_run, build_site_bundle, metric_tables, paired_calendar_bootstrap
    config = json.loads((src / "evidence/FREEZE.json").read_text())
    prior = json.loads((src / "results/development_deployments.json").read_text())
    test = json.loads((src / "results/test_eligibility.json").read_text())
    development_ids = {d["deployment"].split("__")[1] for d in prior}
    late_ids = {d["instrument"] for d in test}
    assert {d["deployment"].split("__")[0] for d in prior} == {"Manchester"}
    assert all(pd.Timestamp(d["start"]) >= pd.Timestamp("2021-01-01") for d in test)
    data = read_data()
    bundles, exposure, inventory = [], [], []
    for site in SITES:
        fleet = make_site(site, stage="development", **config["calibrator"])
        assert fleet["times"].max() < pd.Timestamp("2021-01-01")
        common = fleet["score_masks"] & (np.arange(len(fleet["y"]))[None, :] >= fleet["ready"][:, None] + 168)
        meta = fleet["metadata"]
        positions = {m["deployment"]: i for i, m in enumerate(meta)}
        site_rows = data.loc[(data.site == site) & (data.timestamp < "2021-01-01")]
        for deployment, group in site_rows.groupby("deployment"):
            first = group.timestamp.min()
            train = group.timestamp < first + pd.Timedelta(hours=336)
            usable = group.x.notna() & group.y.notna()
            ix = positions.get(deployment)
            inst = group.instrument.iloc[0]
            paired_n = int(((~train) & usable).sum())
            train_n = int((train & usable).sum())
            assert (ix is not None) == (paired_n >= 672 and train_n >= 72)
            inventory.append(dict(site=site, deployment=deployment, instrument=inst, eligible=ix is not None,
                                  initialization_pairs=train_n, postcommission_pairs=paired_n,
                                  common_hours=int(common[ix].sum()) if ix is not None else 0,
                                  first_scored=str(fleet["times"][common[ix]][0]) if ix is not None else None,
                                  last_scored=str(fleet["times"][common[ix]][-1]) if ix is not None else None,
                                  physical_id_in_Manchester_development=inst in development_ids,
                                  physical_id_in_original_test=inst in late_ids))
        periodic, _ = fixed_site_mask(len(fleet["y"]), min(fleet["ready"]), fleet["initialization_mask"],
                                      budget=48, phase=config["periodic_phase"])
        arguments = (fleet["models"], fleet["y"], fleet["ready"], fleet["initialization_mask"])
        runs = {}
        for policy in METHODS:
            print(f"Starting {site} {policy}", flush=True)
            if policy == "periodic":
                z = run_site_fixed(*arguments, periodic, delay=72, shared_setup=True)
            else:
                z = run_site(*arguments, budget=48, block=672, max_starts=4, policy="risk_fixed",
                             horizon=168 if policy == "original" else 240, threshold_scale=1.25, fixed_length=12,
                             delay=72, shared_setup=True, delay_aware=policy == "retained")
            q = z["query"]
            assert int(q.sum()) == int(periodic.sum()) and not np.any(q & fleet["initialization_mask"])
            if policy != "periodic":
                assert max(z["starts"]) <= 4
            pred = np.maximum(z["pred"], 0.)
            run = Run(site=site, budget=48, method=policy, pred=pred, y=fleet["y"], times=fleet["times"],
                      score_masks=common, query=q, initmask=fleet["initialization_mask"], metadata=meta)
            validate_run(run)
            runs[policy] = run
            np.savez_compressed(out / f"{site}_{policy}.npz", query=q, pred=pred, y=fleet["y"],
                                common_mask=common, times=fleet["times"].to_numpy(dtype="datetime64[h]"),
                                instruments=np.asarray([m["instrument"] for m in meta]), initmask=fleet["initialization_mask"])
            exposure.append(dict(site=site, policy=policy, charged_attempts=int(q.sum()),
                                 initialization_hours=int(fleet["initialization_mask"].sum()),
                                 common_hours=int(common.sum()), scored_instruments=len(meta)))
        bundles.append(build_site_bundle(runs, methods=METHODS))
    pd.DataFrame(inventory).to_csv(out / "inventory.csv",index=False)
    pd.DataFrame(exposure).to_csv(out / "access.csv",index=False)
    tables = metric_tables(bundles)
    for name in ("aggregate_metrics","site_metrics","instrument_metrics"):
        tables[name].to_csv(out / f"{name}.csv", index=False)
    boot = paired_calendar_bootstrap(bundles, n_replicates=1000, block_days=7, seed=20261127)
    assert boot["diagnostics"]["complete"]
    rmse = tables["aggregate_metrics"].set_index("method").macro_instrument_rmse
    np.testing.assert_allclose(rmse.loc[list(METHODS)], boot["observed_primary"])
    lo, hi = np.quantile(boot["primary"][:,2] - boot["primary"][:,0], [.025,.975])
    result = dict(retained_minus_periodic=float(rmse["retained"]-rmse["periodic"]), lower=float(lo), upper=float(hi),
                  bootstrap=boot["diagnostics"])
    (out / "primary_contrast.json").write_text(json.dumps(result,indent=2))
    print(tables["aggregate_metrics"].to_string(index=False), flush=True)
    print(json.dumps(result,indent=2), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path,
                        help="Extracted v1.0.0 archive directory with scripts, datasets, evidence and results")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    hashes = prepare(args.archive, args.out / "work")
    import numba
    import scipy
    manifest = dict(hashes=hashes, runner_sha256=sha(Path(__file__)), python=sys.version.split()[0],
                    numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, numba=numba.__version__)
    (args.out / "implementation.json").write_text(json.dumps(manifest,indent=2))
    run(args.archive, args.out)
