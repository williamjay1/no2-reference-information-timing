"""Audit archived London/York site arrays for prior coverage of evaluation records."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

def scan(root, out):
    rows = []
    for site in ("London", "York"):
        for file in sorted((root / "results").rglob(f"*{site}*.npz")):
            with np.load(file, allow_pickle=False) as archive:
                if "times" in archive:
                    times = archive["times"]
                    first, last = str(times[0]), str(times[-1])
                    field = "site clock"
                else:
                    metadata = json.loads(archive["metadata_json"].item())
                    first, last = metadata["start"], metadata["end"]
                    field = "deployment metadata"
                rows.append(dict(site=site, archive=file.relative_to(root).as_posix(),
                                 first=str(pd.Timestamp(first)), last=str(pd.Timestamp(last)), source=field))
    frame = pd.DataFrame(rows)
    assert len(frame) > 0 and (pd.to_datetime(frame["first"]) >= pd.Timestamp("2021-01-01")).all()
    frame.to_csv(out, index=False)
    print(frame.groupby("site").agg(archives=("archive","size"), earliest=("first","min"),latest=("last","max")))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scan(args.archive, args.out)

