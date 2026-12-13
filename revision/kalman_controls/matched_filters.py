"""Matched post hoc controls on the two archived first-transfer calendars."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "qualification" / "individual_external"
ENGINE = HERE.parent / "external_calibration" / "engine"
FIELD = EXT / "transport_field"
sys.path.insert(0, str(EXT / "engine"))
import transport

CONTROL_NAMES = ("frozen_slopes", "zero_coefficient_noise")
CALENDARS = ("D", "P")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(model, y_booked, start, mode):
    """Advance the event state and issue each estimate before the release at that hour."""
    mean = model["m"].copy()
    covariance = model["P"].copy()
    noise = model["Q"].copy()
    transition = model["F"]
    if mode == "frozen_slopes":
        covariance[:, 1:-1] = 0
        covariance[1:-1, :] = 0
        noise[1:-1] = 0
    elif mode == "zero_coefficient_noise":
        noise[:-1] = 0
    elif mode != "full":
        raise ValueError(mode)

    transition_outer = np.outer(transition, transition)
    process = np.diag(noise)
    output = np.full(len(y_booked), np.nan)
    h = np.ones_like(mean)
    for t in range(start, min(len(output), start + 672)):
        u = t - 72
        if u >= start:
            mean *= transition
            covariance *= transition_outer
            covariance += process
        if model["valid"][t]:
            # Only the AR mean decays while propagating the event state to output time.
            steps = min(72, t - start + 1)
            raw = model["phi"][t] @ mean[:-1] + mean[-1] * transition[-1] ** steps
            output[t] = max(0.0, raw)
        if u >= start and model["valid"][u] and np.isfinite(y_booked[u]):
            h[:-1] = model["phi"][u]
            cross = covariance @ h
            variance = model["r"] + h @ cross
            mean += cross * ((y_booked[u] - h @ mean) / variance)
            covariance -= np.outer(cross, cross) / variance
            covariance = (covariance + covariance.T) / 2
    return output


def registrations():
    devices = pd.read_csv(FIELD / "devices.csv")
    devices = devices[(devices.kind == "first_move") & devices.evaluable].copy()
    assert len(devices) == devices.physical_id.nunique() == 33
    assert (transport.dates(devices.issue) <= transport.dates(devices.target_start)).all()
    return devices.set_index("forecast_row").sort_index()


def replay(rebuilt, california):
    engine = transport.setup_engine(ENGINE)
    original = json.loads((EXT / "transport_lock.json").read_text())["inputs"]
    prefixes = sorted(rebuilt.glob("batches/*/short/prefix.parquet"))
    assert len(prefixes) == 4 and all(file_digest(p) in original.values() for p in prefixes)
    sources = transport.origin_models(engine, rebuilt)
    roster = registrations()
    links = pd.read_csv(FIELD / "channel_links.csv")
    links = links[links.forecast_row.isin(roster.index)].copy()
    for col in ("origin_start", "target_start"):
        links[col] = transport.dates(links[col])
    events = pd.read_parquet(FIELD / "queries.parquet")
    assert not events.duplicated(["calendar_id", "time"]).any()
    budget = pd.read_csv(FIELD / "budget.csv")
    assert (budget.D_paid == budget.P_paid).all()
    assert (budget.D_paid == budget.quota).all()
    assert budget[["D_bookings", "P_bookings"]].max().max() <= 4
    hours = pd.read_parquet(FIELD / "hourly_losses.parquet")
    result = []
    for panel in pd.read_csv(EXT / "panels_portable.csv").itertuples():
        if panel.study not in set(roster.study):
            continue
        path = california if panel.study == "California_MetaSense" else EXT / panel.path
        assert file_digest(path) == panel.sha256
        data = engine.normalized_input(pd.read_parquet(path))
        for (calendar, site), group in links[links.study == panel.study].groupby(["calendar_id", "site"]):
            schedule = events[events.calendar_id == calendar].sort_values("time")
            times = pd.DatetimeIndex(schedule.time)
            assert times.equals(pd.date_range(times[0], periods=len(times), freq="h"))
            station = data[data.site == site]
            truth = station.groupby("time").y.first().reindex(times).to_numpy(float)
            booked = {}
            for arm in CALENDARS:
                allowed = schedule[arm + "_q"].to_numpy(bool)
                assert allowed.sum() == budget.loc[budget.calendar_id == calendar, arm + "_paid"].sum()
                delivered = schedule[arm + "_delivered"].to_numpy(bool)
                assert np.all(~delivered | (allowed & np.isfinite(truth)))
                booked[arm] = np.where(delivered, truth, np.nan)

            for key, rows in group.groupby("forecast_row"):
                baseline = hours[hours.forecast_row == key].sort_values("time")
                ix = times.get_indexer(baseline.time)
                assert (ix >= 0).all() and (baseline.calendar_id == calendar).all()
                assert baseline.field_age.between(168, 671).all()
                assert len(ix) == roster.loc[key, "common_hours"] >= 168
                entry = baseline[["forecast_row", "time"]].copy()
                models = []
                for row in rows.itertuples():
                    source = sources[(row.study, row.physical_id, row.origin, row.origin_start)]
                    prior = next(m for m in source if m["channel"] == row.source_channel)
                    observed = station[(station.physical_id == row.physical_id)
                                       & (station.deployment == row.target_channel)
                                       & (station.deployment_start == row.target_start)]
                    models.append(transport.transplant(prior, observed, times))
                start = times.get_loc(rows.target_start.iloc[0])
                for arm in CALENDARS:
                    for mode in ("full", *CONTROL_NAMES):
                        predictions = np.stack([predict(m, booked[arm], start, mode)[ix] for m in models])
                        np.testing.assert_array_equal(np.isfinite(predictions).sum(axis=0), baseline.channel_count)
                        loss = np.nanmean((predictions - truth[ix]) ** 2, axis=0)
                        if mode == "full":
                            np.testing.assert_allclose(loss, baseline["se_" + arm], atol=1e-8, rtol=1e-8)
                        else:
                            entry[arm + "_" + mode] = loss
                result.append(entry)
    return pd.concat(result).sort_values(["forecast_row", "time"]).reset_index(drop=True)


def summarize(table):
    devices = registrations()
    h = pd.read_parquet(FIELD / "hourly_losses.parquet")
    hours = h[h.forecast_row.isin(devices.index)].merge(
        table, on=["forecast_row", "time"], how="outer", validate="one_to_one", indicator=True)
    assert len(hours) == 15885 and hours._merge.eq("both").all()
    by_device = hours.groupby("forecast_row")
    np.testing.assert_array_equal(by_device.size(), devices.common_hours)
    cards = devices[["study", "physical_id", "site", "unit", "common_hours"]].copy()
    rows = []
    for arm in CALENDARS:
        cards[arm + "_full"] = np.sqrt(by_device["se_" + arm].mean())
        np.testing.assert_allclose(cards[arm + "_full"], devices["RMSE_" + arm])
        for mode in CONTROL_NAMES:
            label = arm + "_" + mode
            assert np.isfinite(hours[label]).all()
            cards[label] = np.sqrt(by_device[label].mean())
            for study, group in [("All", cards), *list(cards.groupby("study"))]:
                log_ratio = np.log(group[arm + "_full"] / group[label])
                clusters = log_ratio.groupby([group.study, group.site], sort=True).agg(["sum", "size"])
                n = len(clusters)
                rng = np.random.default_rng(20261127)
                draws = rng.integers(n, size=(5000, n))
                boot = clusters["sum"].values[draws].sum(axis=1) / clusters["size"].values[draws].sum(axis=1)
                lo, hi = np.percentile(100 * (1 - np.exp(boot)), [2.5, 97.5])
                rows.append(dict(calendar=arm, control=mode, study=study, sites=n,
                                 devices=len(group), device_hours=int(group.common_hours.sum()),
                                 full_wins=int((log_ratio < -1e-10).sum()),
                                 tied=int((log_ratio.abs() <= 1e-10).sum()),
                                 full_losses=int((log_ratio > 1e-10).sum()),
                                 reduction_pct=100 * (1 - np.exp(log_ratio.mean())),
                                 lower_pct=lo, upper_pct=hi))
    return cards, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--california", type=Path)
    parser.add_argument("--rebuilt", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    saved = HERE / "results"
    if args.out:
        if not (args.rebuilt and args.california):
            parser.error("Use --california and --rebuilt for full replay")
        table = replay(args.rebuilt.resolve(), args.california.resolve())
    else:
        if args.rebuilt or args.california:
            parser.error("Supply --out for full replay, or no arguments for verification")
        table = pd.read_parquet(saved / "losses.parquet")
    cards, summary = summarize(table)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        table.to_parquet(args.out / "losses.parquet", index=False)
        cards.to_csv(args.out / "device_rmse.csv")
        summary.to_csv(args.out / "summary.csv", index=False)
    else:
        pd.testing.assert_frame_equal(cards.reset_index(), pd.read_csv(saved / "device_rmse.csv"), check_dtype=False)
        pd.testing.assert_frame_equal(summary, pd.read_csv(saved / "summary.csv"), check_dtype=False)
    print(summary[summary.study == "All"].to_string(index=False))


if __name__ == "__main__":
    main()
