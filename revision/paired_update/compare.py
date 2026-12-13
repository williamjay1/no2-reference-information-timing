"""Cross two archived calendars with three calibration methods on first transfers."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "qualification" / "individual_external"
ENGINE = HERE.parent / "external_calibration" / "engine"
SCORES = EXT / "transport_controls_field"
FIELDS = EXT / "transport_field"


def extra_losses(rebuilt, california):
    """Reuse the original transported models, station roster and permissions."""
    sys.path.insert(0, str(EXT / "engine"))
    import transport as tr
    from transport_controls import first_available_shared_offset

    rt = tr.setup_engine(ENGINE)
    models = tr.origin_models(rt, rebuilt)
    links = pd.read_csv(FIELDS / "channel_links.csv")
    for col in ["origin_start", "target_start"]:
        links[col] = tr.dates(links[col])
    queries = pd.read_parquet(FIELDS / "queries.parquet")
    budget = pd.read_csv(FIELDS / "budget.csv")
    assert (budget.D_paid == budget.P_paid).all()
    assert (budget.D_paid == budget.quota).all()
    losses = pd.read_parquet(SCORES / "hourly_controls.parquet")
    devices = pd.read_csv(SCORES / "devices.csv")
    keep = devices.query("evaluable and kind == 'first_move'")
    assert len(keep) == keep.physical_id.nunique() == 33
    losses = losses[losses.forecast_row.isin(keep.forecast_row)]
    parts = []
    for panel in pd.read_csv(EXT / "panels_portable.csv").itertuples():
        path = california if pd.isna(panel.path) else EXT / panel.path
        assert tr.sha(path) == panel.sha256
        data = rt.normalized_input(pd.read_parquet(path))
        for (cid, site), rows in links[links.study == panel.study].groupby(["calendar_id", "site"]):
            if cid not in set(keep.calendar_id):
                continue
            query = queries[queries.calendar_id == cid].sort_values("time")
            times = pd.DatetimeIndex(query.time)
            assert times.equals(pd.date_range(times[0], periods=len(times), freq="h"))
            target = data[data.site == site]
            ref = target.groupby("time").y.first().reindex(times).to_numpy(float)
            frozen = {}
            for key, group in rows.groupby("forecast_row"):
                estimates = []
                for item in group.itertuples():
                    source = models[(item.study, item.physical_id, item.origin, item.origin_start)]
                    prior = next(s for s in source if s["channel"] == item.source_channel)
                    local = target[(target.physical_id == item.physical_id)
                                   & (target.deployment == item.target_channel)
                                   & (target.deployment_start == item.target_start)]
                    model = tr.transplant(prior, local, times)
                    estimate = np.maximum(0, model["phi"] @ model["m"][:-1])
                    estimates.append(np.where(model["valid"], estimate, np.nan))
                frozen[key] = np.stack(estimates)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "All-NaN slice encountered")
                fleet = np.stack([np.nanmedian(x, axis=0) for x in frozen.values()])
            for arm in ["D", "P"]:
                mask = query[arm + "_q"].to_numpy(bool)
                assert mask.sum() == budget[budget.calendar_id == cid][arm + "_paid"].sum()
                available = np.where(mask, ref, np.nan)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "All-NaN slice encountered")
                    common, _ = first_available_shared_offset(fleet, available, mask)
                for key, initial in frozen.items():
                    base = losses[losses.forecast_row == key].sort_values("time")
                    if base.empty:
                        continue
                    ix = times.get_indexer(base.time)
                    assert (ix >= 0).all()
                    x = initial[:, ix]
                    assert np.array_equal(np.isfinite(x).sum(axis=0), base.channel_count)
                    np.testing.assert_allclose(np.nanmean((x - ref[ix])**2, axis=0), base.se_F,
                                               rtol=1e-10, atol=1e-8)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", "All-NaN slice encountered")
                        private, used = first_available_shared_offset(initial, available, mask)
                    new = base[["forecast_row", "time"]].copy()
                    new[arm + "_private_history"] = used[ix]
                    for method, offset in [("common", common), ("private", private)]:
                        predictions = np.maximum(0, x + offset[ix])
                        new[arm + "_" + method] = np.nanmean((predictions - ref[ix])**2, axis=0)
                    if arm == "D":
                        np.testing.assert_allclose(new.D_common, base.se_shared_offset, rtol=1e-10, atol=1e-8)
                    parts.append((arm, new))
    extra = losses[["forecast_row", "time"]].copy()
    for arm in ["P", "D"]:
        group = pd.concat([frame for a, frame in parts if a == arm])
        extra = extra.merge(group, validate="one_to_one", on=["forecast_row", "time"])
    assert len(extra) == len(losses) == 15885
    return extra.drop(columns="D_common").sort_values(["forecast_row", "time"]).reset_index(drop=True)


def summarize(extra, output):
    audit = pd.read_csv(EXT / "evaluation" / "device_decisions_and_outcomes.csv")
    devices = audit.query("kind == 'first_move' and evaluable").set_index("forecast_row")
    masked = pd.read_parquet(SCORES / "hourly_controls.parquet")
    masked = masked[masked.forecast_row.isin(devices.index)]
    hours = masked.merge(extra, on=["forecast_row", "time"], validate="one_to_one")
    assert len(hours) == len(masked) == 15885
    assert (hours.groupby("forecast_row").size().sort_index() == devices.common_hours.sort_index()).all()
    hours = hours.rename(columns={"se_P": "P_full", "se_D": "D_full", "se_shared_offset": "D_common"})
    measures = ["P_full", "P_common", "P_private", "D_full", "D_common", "D_private", "se_clock", "se_F"]
    assert np.isfinite(hours[measures]).all().all()
    summaries = []

    def reduce(frame, name):
        grouped = frame.groupby("forecast_row")
        rmse = grouped[measures].mean().pow(0.5)
        rmse["hours"] = grouped.size()
        keys = ["study", "site", "physical_id", "unit", "target_start", "update_choose_D"]
        d = devices[keys].join(rmse, how="inner").query("hours >= 168").copy()
        d.to_csv(output / (name + "_devices.csv"))
        return d

    def contrast(d, name, test, ref, second=None):
        ratio = d[test] / d[ref]
        if second:
            ratio = ratio / (d[second[0]] / d[second[1]])
        groups = np.log(ratio).groupby([d.study, d.site], sort=True)
        total, count = groups.sum().to_numpy(), groups.size().to_numpy()
        rng = np.random.default_rng(20261127)
        indices = rng.integers(len(count), size=(5000, len(count)))
        stat = total[indices].sum(axis=1) / count[indices].sum(axis=1)
        low, high = np.percentile(-100 * np.expm1(stat), [2.5, 97.5])
        summaries.append(dict(sample=name, comparison=test + "/" + ref if not second else "ratio_of_ratios",
                              n=len(d), destinations=len(count), hours=d.hours.sum(), wins=(ratio < 1 - 1e-10).sum(),
                              ties=(np.abs(ratio - 1) <= 1e-10).sum(),
                              reduction=-100 * np.expm1(np.log(ratio).mean()), low=low, high=high))

    concurrent = hours[hours.groupby(["calendar_id", "time"]).forecast_row.transform("size") >= 2]
    all_first = reduce(hours, "all")
    same_site = reduce(concurrent, "concurrent")
    for name, d in [("first", all_first), ("concurrent", same_site)]:
        for schedule in ["D", "P"]:
            for baseline in ["common", "private"]:
                contrast(d, name, schedule + "_full", schedule + "_" + baseline)
        for method in ["full", "common", "private"]:
            contrast(d, name, "D_" + method, "P_" + method)
        contrast(d, name, "D_full", "D_common", ("P_full", "P_common"))
    for study in sorted(all_first.study.unique()):
        contrast(all_first[all_first.study != study], "omit_" + study, "D_full", "D_common")
    pairs = []
    for cid, pool in hours.groupby("calendar_id"):
        for a, b in combinations(sorted(pool.forecast_row.unique()), 2):
            left = pool[pool.forecast_row == a].set_index("time")
            right = pool[pool.forecast_row == b].set_index("time")
            ix = left.index.intersection(right.index)
            if len(ix) < 168:
                continue
            starts = pd.to_datetime(devices.loc[[a, b], "target_start"], format="mixed")
            row = dict(calendar_id=cid, hours=len(ix), separation_h=abs(starts[a]-starts[b])/pd.Timedelta(hours=1))
            for side, data, key in [("a", left, a), ("b", right, b)]:
                full, common = np.sqrt(data.loc[ix, ["D_full", "D_common"]].mean().to_numpy())
                row[side] = devices.loc[key, "physical_id"]
                row[side + "_choose_full"] = bool(devices.loc[key, "update_choose_D"])
                row[side + "_full"], row[side + "_common"] = full, common
            row["opposite"] = (row["a_full"]-row["a_common"])*(row["b_full"]-row["b_common"]) < 0
            row["both_correct"] = all(row[x+"_choose_full"] == (row[x+"_full"] < row[x+"_common"]) for x in ["a","b"])
            pairs.append(row)
    pd.DataFrame(pairs).to_csv(output / "pairs.csv", index=False)
    report = pd.DataFrame(summaries)
    report.to_csv(output / "contrasts.csv", index=False)
    print(report.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, help="reconstructed_inputs from reproduce_individual.py")
    parser.add_argument("--california", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.rebuilt:
        if not args.california:
            parser.error("--rebuilt requires --california")
        additions = extra_losses(args.rebuilt, args.california)
        additions.to_parquet(args.out / "added_losses.parquet", index=False)
    else:
        additions = pd.read_parquet(HERE / "results" / "added_losses.parquet")
    summarize(additions, args.out)
