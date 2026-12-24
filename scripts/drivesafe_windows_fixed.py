"""
The 60 s UAH windows with both DriveSafe scores, the input of every AI_opt script (ai_opt_*.py, extended_index.py,
signal_study.py).

    python scripts/drivesafe_windows_fixed.py

SEMANTIC_ONLINE.txt holds two groups of eleven columns (total score, seven sub-scores, three ratios). Its description
calls columns 4 to 14 the last minute and columns 16 to 26 the trip so far. The files show the opposite: the last row
of the first group equals the final score of the trip, and the second group recovers 60 s after a single event.
scripts/drivesafe_compare.py reads the first group (ds_*, the trip so far); this script adds the second one (win_*,
the last minute). Input data/drivesafe_windows.csv, output data/drivesafe_windows_fixed.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from drivesafe_compare import ROOT  # noqa: E402

LAST_MINUTE = {"win_aggr": 25, "win_total": 15, "win_speed": 21, "win_follow": 22}     # 0 based columns


def main():
    w = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows.csv"))
    out = {c: np.full(len(w), np.nan) for c in LAST_MINUTE}
    for trip, g in w.groupby("trip"):
        on = np.loadtxt(os.path.join(ROOT, trip.split("-")[2], trip, "SEMANTIC_ONLINE.txt"))
        for i, end in zip(g.index, g["end"]):
            row = on[np.abs(on[:, 0] - end).argmin()]
            for c, k in LAST_MINUTE.items():
                out[c][i] = row[k]
    w.assign(**out).to_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"), index=False)
    print(f"{len(w)} windows, {w['trip'].nunique()} trips")


if __name__ == "__main__":
    main()
