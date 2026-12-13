"""Explore calendar phase conditional on a realized delay-aware within-block spacing pattern.

Usage: python spacing_replay.py --project <unpacked v1.0.0 project> --work <working directory>
With NumPy, pandas, pyarrow and Numba installed. Inputs and code are copied to the
work drive. This retrospective intervention on calendars does not define an online policy.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

SITES = ("Manchester", "London", "York")
SEEDS = range(731000, 731100)
BLOCK = 672
DELAY = 72

def admissible_blocks(q, init, starts, lengths, origin):
    blocks = []
    for left in range(origin, len(q), BLOCK):
        right = min(left + BLOCK, len(q))
        paid = np.flatnonzero(q[left:right]) + left
        accepted = [0]
        if len(paid):
            # If commissioning interrupted a committed window, reproduce that
            # interruption after translation. Do not split one commitment in two.
            pauses = []
            for t in np.flatnonzero(starts[left:right]) + left:
                requested = paid[paid >= t][:int(lengths[t])]
                assert len(requested) == int(lengths[t])
                pauses.extend(j for j in range(t, requested[-1] + 1) if init[j])
            breaks = np.asarray(pauses, dtype=int)
            accepted = [d for d in range(left - paid[0], right - paid[-1])
                        if not np.any(init[paid+d]) and np.all(init[breaks+d])]
            assert 0 in accepted
            assert starts[left:right].sum() <= 4
        blocks.append((left, right, paid, np.asarray(accepted)))
    return blocks

def score(pred, y, mask, metadata):
    rows = []
    for device in sorted({r["instrument"] for r in metadata}):
        ix = [i for i, r in enumerate(metadata) if r["instrument"] == device]
        m = mask[ix]
        active = m.any(axis=0)
        n = m.sum(axis=0)[active]
        err = np.where(m, pred[ix] - y[None, :], 0.0)[:, active]
        rows.append((device, int(active.sum()), float(np.sum((err**2).sum(axis=0)/n))))
    return rows

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    opt = ap.parse_args()
    root, work = opt.project.resolve(), opt.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if root == work or root in work.parents:
        raise ValueError("Use a work directory outside the deposited archive")
    cache = work / "_input"
    cache.mkdir(exist_ok=True)
    files = ["scripts/site_data.py", "scripts/study_data.py", "scripts/calibration_engine.py",
             "scripts/revision6_contract_controller.py", "datasets/no2_hourly_oob.parquet",
             "datasets/reference_no2_ratified.parquet", "evidence/FREEZE.json"]
    paths = {}
    for site in SITES:
        name = f"{site}_B48_aware_retained_d72_shared1.npz"
        path = root / "results" / "revision6" / "fixed_delay_corrected" / name
        if not path.exists():
            path = root / "results" / "revision6" / "fixed_delay" / name
        files.append(str(path.relative_to(root)))
        paths[site] = cache / path.relative_to(root)
    for file in files:
        dst = cache / file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / file, dst)
    os.environ["NUMBA_CACHE_DIR"] = str(work / "_compiled")
    sys.path.insert(0, str(cache / "scripts"))
    from site_data import make_site
    from revision6_contract_controller import run_site_fixed
    config = json.loads((cache / "evidence/FREEZE.json").read_text())["calibrator"]
    device_rows, block_rows, shift_rows = [], [], []
    for si, site in enumerate(SITES):
        f = make_site(site, **config)
        with np.load(paths[site], allow_pickle=False) as src:
            q, mask = src["query"], src["score_masks"]
            init, pred_ref = src["initmask"], src["pred"]
            starts, lengths = src["start_mask"], src["chosen_lengths"]
            np.testing.assert_array_equal(src["y"], f["y"])
        origin = int(min(f["ready"]))
        np.testing.assert_array_equal(mask, f["score_masks"] & (np.arange(len(q))[None, :] >= f["ready"][:, None] + 168))
        np.testing.assert_array_equal(init, f["initialization_mask"])
        blocks = admissible_blocks(q, init, starts, lengths, origin)
        for bi, (left, right, paid, shifts) in enumerate(blocks):
            block_rows.append(dict(site=site, block=bi, first_hour=str(f["times"][left]), hours=right-left,
                                   paid_hours=len(paid), starts=int(starts[left:right].sum()),
                                   feasible_offsets=len(shifts), min_offset=int(min(shifts)), max_offset=int(max(shifts))))
        for seed in [-1, *SEEDS]:
            q_new = np.zeros_like(q)
            rng = np.random.default_rng(np.random.SeedSequence([max(0, seed), si]))
            for bi, (left, right, paid, shifts) in enumerate(blocks):
                offset = 0 if seed < 0 else int(rng.choice(shifts))
                q_new[paid + offset] = True
                translated = np.flatnonzero(q_new[left:right]) + left
                np.testing.assert_array_equal(translated, paid + offset)
                assert len(translated) == len(paid)
                if seed >= 0:
                    shift_rows.append(dict(seed=seed, site=site, block=bi, offset_h=offset))
            assert not np.any(q_new & init) and int(q_new.sum()) == int(q.sum())
            z = run_site_fixed(f["models"], f["y"], f["ready"], init, q_new, delay=DELAY, shared_setup=True)
            np.testing.assert_array_equal(z["query"], q_new)
            pred = np.maximum(z["pred"], 0.)
            if seed == -1:
                np.testing.assert_allclose(pred, pred_ref, equal_nan=True, rtol=2e-11, atol=2e-11)
            assert np.isfinite(pred[mask]).all()
            for device, hours, se in score(pred, f["y"], mask, f["metadata"]):
                device_rows.append(dict(seed=seed,site=site,instrument=device,hours=hours,squared_error_sum=se))
        print(site, len(blocks), int(q.sum()), "complete", flush=True)
    dev = pd.DataFrame(device_rows)
    dev.to_csv(work/"spacing_device_site.csv", index=False)
    pooled = dev.groupby(["seed","instrument"], as_index=False)[["hours","squared_error_sum"]].sum()
    pooled["rmse_ppb"] = np.sqrt(pooled.squared_error_sum/pooled.hours)
    res = pooled.groupby("seed")["rmse_ppb"].mean().reset_index(name="instrument_mean_rmse_ppb")
    assert pooled.groupby("seed")["instrument"].nunique().eq(18).all()
    assert pooled.groupby("seed")["hours"].sum().eq(59674).all()
    np.testing.assert_allclose(res.iloc[0,1], 4.664218949132904, rtol=1e-11, atol=1e-11)
    res.to_csv(work/"spacing_calendars.csv", index=False)
    block = pd.DataFrame(block_rows)
    block.to_csv(work/"spacing_blocks.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(work/"spacing_offsets.csv", index=False)
    moved = res.loc[res.seed >= 0, "instrument_mean_rmse_ppb"]
    original = float(res.loc[res.seed == -1, "instrument_mean_rmse_ppb"].iloc[0])
    s = dict(seed_count=len(moved), observed=original, translated_mean=float(moved.mean()),
             translated_median=float(moved.median()), translated_min=float(moved.min()),
             translated_max=float(moved.max()), n_lower=int((moved<original).sum()),
             nonempty_blocks=int((block.paid_hours>0).sum()), movable_blocks=int((block.feasible_offsets>1).sum()),
             total_blocks=len(block), paid=int(block.paid_hours.sum()))
    print(s)
    (work/"spacing_summary.json").write_text(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()

