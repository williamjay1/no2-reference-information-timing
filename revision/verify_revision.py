"""Recompute the headline results and check the derived archive offline."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def run(*arguments):
    subprocess.run([sys.executable, "-B", *map(str, arguments)], cwd=ROOT, check=True)


def main():
    uk = pd.read_csv(ROOT / "revision_analyses/calendar/audit/verified_devices.csv")
    delay = uk.query("delay == 72 and method == 'aware_retained' and comparator == 'periodic'")
    assert len(delay) == delay.instrument.nunique() == 18
    np.testing.assert_allclose(
        delay[["method_rmse", "comparator_rmse"]].mean(), [4.6642189491, 5.0604528885],
        rtol=0, atol=1e-8,
    )
    print("Verified original QUANT 72 hour comparison on 18 devices.", flush=True)

    run("qualification/verify_individual_tables.py", "qualification/individual_external")
    with tempfile.TemporaryDirectory(prefix="no2_revision_") as folder:
        generated = Path(folder) / "comparison"
        run("paired_update/compare.py", "--out", generated)
        expected = ROOT / "paired_update/results"
        for name in ("all_devices.csv", "concurrent_devices.csv", "pairs.csv", "contrasts.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(generated / name), pd.read_csv(expected / name))
        result = pd.read_csv(generated / "contrasts.csv").query(
            "sample == 'first' and comparison == 'D_full/D_common'"
        ).iloc[0]
        assert (result.n, result.destinations, result.hours, result.wins) == (33, 19, 15885, 25)
        np.testing.assert_allclose(result.reduction, 20.115256, atol=1e-6)
    run("paired_update/availability.py")
    run("kalman_controls/matched_filters.py")
    print("Archived scores and access verified.", flush=True)


if __name__ == "__main__":
    main()

