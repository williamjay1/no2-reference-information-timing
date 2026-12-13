"""Audit station requests and device-specific access on the first 28 days after arrival."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "qualification" / "individual_external"
HOUR = pd.Timedelta(hours=1)


def audit():
    devices = pd.read_csv(EXT / "transport_controls_field" / "devices.csv")
    devices = devices[(devices.kind == "first_move") & devices.evaluable]
    assert len(devices) == devices.physical_id.nunique() == 33
    requests = pd.read_parquet(EXT / "transport_field" / "queries.parquet")
    assert not requests.duplicated(["calendar_id", "time"]).any()
    hours = pd.read_parquet(EXT / "transport_controls_field" / "hourly_controls.parquet")
    extra = pd.read_parquet(HERE / "results" / "added_losses.parquet")
    hours = hours.merge(extra, on=["forecast_row", "time"], validate="one_to_one")
    assert len(hours) == devices.common_hours.sum() == 15885

    results = []
    for row in devices.sort_values("forecast_row").itertuples():
        start = pd.Timestamp(row.target_start)
        end = pd.Timestamp(row.destination_end)
        calendar = requests[requests.calendar_id == row.calendar_id].sort_values("time")
        visit = calendar[calendar.time.between(start, end)].copy()
        visit["age"] = (visit.time - start) / HOUR
        first = visit[visit.age < 672]
        np.testing.assert_array_equal(first.age.to_numpy(), np.arange(672))
        scored = hours[hours.forecast_row == row.forecast_row].sort_values("time")
        assert len(scored) == row.common_hours and (scored.calendar_id == row.calendar_id).all()
        np.testing.assert_array_equal((scored.time - start) / HOUR, scored.field_age)
        final_age = int(scored.field_age.max())
        assert 168 <= final_age <= 671
        result = dict(forecast_row=row.forecast_row, physical_id=row.physical_id,
                      calendar_id=row.calendar_id, arrival_utc=row.target_start,
                      scored_hours=len(scored), last_scored_age_h=final_age,
                      D_min_common_history=int(scored.offset_innovations.min()))
        for arm in ("D", "P"):
            query = arm + "_q"
            booked = visit.loc[visit[query], "age"]
            history = scored[arm + "_private_history"]
            timely = first[first.age + 73 <= final_age]
            assert history.between(0, 24).all() and history.is_monotonic_increasing
            result[arm + "_attempts_0_671"] = int(first[query].sum())
            result[arm + "_first_attempt_age_h"] = int(booked.min()) if len(booked) else None
            result[arm + "_attempts_in_time"] = int(timely[query].sum())
            result[arm + "_released_in_time"] = int((timely[query] & timely[arm + "_delivered"]).sum())
            result[arm + "_hours_without_private_history"] = int((history == 0).sum())
            if not result[arm + "_released_in_time"]:
                assert (history == 0).all()
            if (history == 0).all():
                np.testing.assert_allclose(scored[arm + "_private"], scored.se_F, atol=1e-8, rtol=1e-10)
                np.testing.assert_allclose(scored["se_" + arm], scored.se_F, atol=1e-8, rtol=1e-10)
        results.append(result)
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New CSV file. Omit to verify the distributed CSV.")
    args = parser.parse_args()
    table = audit()
    if args.out:
        table.to_csv(args.out, index=False, mode="x")
    else:
        pd.testing.assert_frame_equal(table, pd.read_csv(HERE / "results" / "availability.csv"),
                                      check_dtype=False)
    for arm in ("D", "P"):
        counts = table[arm + "_attempts_0_671"]
        print(arm, "attempts at ages 0 to 671:", counts.min(), "to", counts.max())
        no_history = table[arm + "_hours_without_private_history"] == table.scored_hours
        print(arm, "devices with no usable local history at any scored hour:", int(no_history.sum()))
        if no_history.any():
            print(table.loc[no_history].to_string(index=False))
