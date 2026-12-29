"""
Runs the analysis again and compares every new table with the one stored in results/.

    python scripts/reproduce.py                         # needs the cleaned tables in data/clean/ (docs/reproduce.md)
    python scripts/reproduce.py --only transfer_model   # one script or several

New tables go to results_check/, so nothing in results/ is changed. Exit code 0: all tables agree to 0.0005.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STORED, NEW = os.path.join(ROOT, "results"), os.path.join(ROOT, "results_check")
SCRIPTS = ["drivesafe_windows", "compare_with_drivesafe", "index_constants", "example_trips", "closeness_term", "learned_curves",
           "index_shapes_and_weights", "unchanged_models", "transfer_model", "evaluate_complete_model", "car_reports", "fitted_weights",
           "unseen_intersection", "figures"]
TOLERANCE = 5e-4


def difference(name):
    """largest difference between the stored and the new table"""
    a, b = (pd.read_csv(os.path.join(folder, name)) for folder in (STORED, NEW))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return np.inf
    numbers = a.select_dtypes("number").columns
    text = [c for c in a if c not in numbers]
    if not a[text].astype(str).equals(b[text].astype(str)):
        return np.inf
    gap = (a[numbers].astype(float) - b[numbers].astype(float)).abs()
    known = a[numbers].isna().to_numpy() == b[numbers].isna().to_numpy()
    return float(np.nanmax(np.r_[gap.to_numpy().ravel(), 0])) if known.all() else np.inf


def main(only):
    os.makedirs(NEW, exist_ok=True)
    for old in os.listdir(NEW):
        if old.endswith(".csv"):
            os.remove(os.path.join(NEW, old))
    begin, failed = time.time(), []
    for script in [s for s in SCRIPTS if not only or s in only]:
        print(f"{script} ...", flush=True)
        run = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script + ".py")], stdout=subprocess.DEVNULL,
                             env={**os.environ, "AGV_RESULT_DIR": NEW, "OMP_NUM_THREADS": "1"})
        if run.returncode:
            failed.append(script)
    agree = not failed
    for name in sorted(n for n in os.listdir(NEW) if n.endswith(".csv")):
        d = difference(name) if os.path.exists(os.path.join(STORED, name)) else np.inf
        agree &= d <= TOLERANCE
        print(f"{'agrees' if d <= TOLERANCE else 'DIFFERS'}  {name}  largest difference {d:.2g}")
    for script in failed:
        print(f"FAILED   {script}")
    print(f"{time.time() - begin:.0f} s")
    return 0 if agree else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="repeat the analysis and compare it with results/")
    p.add_argument("--only", nargs="*", choices=SCRIPTS)
    sys.exit(main(p.parse_args().only))
