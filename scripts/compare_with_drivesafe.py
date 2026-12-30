"""
Table II and the related numbers of Sections IV and V: the index, AI_opt and DriveSafe on unseen UAH drivers.

    python scripts/compare_with_drivesafe.py

Every driver is held out in turn. The cut off is the value at which both errors are equally frequent among the training
drivers. The 95% intervals come from 2,000 resamplings of whole trips. Ground truth: the instruction given to the driver.
Needs data/clean/uah.csv.gz and data/clean/drivesafe_windows.csv.gz.

Writes results/uah_methods.csv      Table II
       results/uah_variants.csv     AI_opt without one input, other memories, unknown terms counted as zero
       results/uah_differences.csv  AI_opt minus DriveSafe
       results/uah_acceleration.csv the acceleration term with and without its sign
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.ai_opt import CONSTANTS, INPUTS, held_out, inputs, plain_index, uah_windows  # noqa: E402
from model.final_index import WEIGHTS  # noqa: E402
from model.statistics import auc, balanced_accuracy, resampled_trips  # noqa: E402
from paths import result  # noqa: E402

METHODS = ["AI_opt", "AI_opt without memory", "plain index", "DriveSafe, last minute", "DriveSafe, trip so far"]


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(result(name), index=False, float_format="%.4f")
    print(d.round(3).to_string(index=False), "\n")


def interval(values):
    return dict(zip(("low", "high"), np.percentile(values, [2.5, 97.5])))


def signed_acceleration(windows, trips, x):
    """mean of |a| or of a over the window, and the index with this term"""
    out = {}
    for name, f in (("magnitude", lambda a: np.minimum(np.abs(a) / 5, 1)), ("signed", lambda a: np.clip(a / 5, -1, 1))):
        z = x.copy()
        for trip, rows in windows.groupby("trip"):
            t, a = trips[trip]["t"], trips[trip]["accel"]
            for i, end in zip(rows.index, rows["end"]):
                z[i, 1] = np.nanmean(f(a[(t > end - 60) & (t <= end)]))
        out[name] = z
    return out


def main():
    windows, trips = uah_windows()
    y, driver = (windows["label"] == "aggressive").to_numpy(), windows["driver"].to_numpy()
    x = inputs(windows, trips)

    def judge(z):
        return held_out(z, y, driver)

    judged = {"AI_opt": judge(x), "AI_opt without memory": judge(np.delete(x, 4, 1)), "plain index": judge(plain_index(x)),
              "DriveSafe, last minute": judge(windows["drivesafe_last_minute"].to_numpy(float)),
              "DriveSafe, trip so far": judge(windows["drivesafe_trip_so_far"].to_numpy(float)),
              "plain index, unknown terms as zero": judge(100 * (np.nan_to_num(x[:, :4]) * WEIGHTS).sum(1)),
              "four terms, fitted": judge(x[:, :4]), "four cues alone": judge(x[:, 5:])}
    judged.update({f"AI_opt without {n}": judge(np.delete(x, i, 1)) for i, n in enumerate(INPUTS) if n != "memory"})
    judged.update({f"AI_opt, memory of {s} s": judge(inputs(windows, trips, {**CONSTANTS, "memory": s}))
                   for s in (60, 150, 600, 1200)})

    samples = resampled_trips(windows["trip"].to_numpy(), y)
    accuracy = {m: np.array([balanced_accuracy(label[i], y[i]) for i in samples]) for m, (_, label) in judged.items()}

    rows = []
    for m in METHODS:
        score, label = judged[m]
        areas = interval([auc(score[i], y[i]) for i in samples])
        rows.append({"method": m, "balanced_accuracy": balanced_accuracy(label, y), **interval(accuracy[m]),
                     "auc": auc(score, y), "auc_low": areas["low"], "auc_high": areas["high"]})
    save(rows, "uah_methods.csv")

    rows = []
    for m, (score, label) in judged.items():
        against = "plain index" if m.startswith("plain") else "AI_opt"
        rows.append({"model": m, "balanced_accuracy": balanced_accuracy(label, y), "auc": auc(score, y), "against": against,
                     "change": balanced_accuracy(label, y) - balanced_accuracy(judged[against][1], y),
                     **interval(accuracy[m] - accuracy[against])})
    save([r for r in rows if not r["model"].startswith("DriveSafe")], "uah_variants.csv")

    save([{"difference": f"{a} minus {b}", "points": balanced_accuracy(judged[a][1], y) - balanced_accuracy(judged[b][1], y),
           **interval(accuracy[a] - accuracy[b])}
          for a in METHODS[:2] for b in METHODS[3:]], "uah_differences.csv")

    save([{"acceleration": name, "auc_of_the_term": auc(z[:, 1], y), "auc_of_the_index": auc(judge(plain_index(z))[0], y)}
          for name, z in signed_acceleration(windows, trips, x).items()], "uah_acceleration.csv")


if __name__ == "__main__":
    main()
