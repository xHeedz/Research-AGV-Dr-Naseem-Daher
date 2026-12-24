"""
The final AI_opt with memory, unchanged, also says what it saw.  (Dr. Daher, 23 Dec 2026)   python scripts/ai_opt_states.py

    signals -> AI_opt (scripts/ai_opt_robust.py) -> label, exactly as before
                  |-> four of its own inputs over the last 60 s -> states, shown beside the label

State                 input of AI_opt that is read
following closely     closeness term
speeding              share of seconds more than 15% above the limit
harsh driving         number of harsh brakes and accelerations
drowsy                lane offset term (drifting in the lane)

A state is shown when its input is higher than in 90% of the normal minutes of the other five drivers (LEVEL). Several
states can be shown at once, or none. The states never enter the label, so the accuracy of AI_opt cannot change; the
script checks that the label of every one of the 1,986 minutes is the same as in scripts/ai_opt_robust.py.
Test: how often each state is shown on normal, drowsy and aggressive trips of drivers who did not set the level.
Outputs data/ai_opt_states.csv, data/ai_opt_states_examples.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ai_opt_robust import equal  # noqa: E402
from constants_audit import NOW, bal, fit, inputs, tables  # noqa: E402
from paths import DATA_DIR  # noqa: E402

LEVEL = 0.90
EXAMPLE = (("D4", "normal", 550, "NORMAL1"), ("D5", "drowsy", 250, "SECONDARY"), ("D1", "aggressive", 710, "MOTORWAY"))      # driver, trip, end, road
STATES = ("following closely", "speeding", "harsh driving", "drowsy")


def signals(X):
    """the four inputs of AI_opt that are read, one column per state; an input that was not measured counts as 0"""
    Z = np.nan_to_num(X)
    return np.c_[Z[:, 2], Z[:, 5], Z[:, 7] + Z[:, 8], Z[:, 3]]


def levels(X_normal):
    return np.quantile(signals(X_normal), LEVEL, axis=0)


def label(X, y, drv, Xnew, dnew):
    """AI_opt with memory, every driver held out in turn: probability and label for the minutes Xnew"""
    p, lab = np.zeros(len(Xnew)), np.zeros(len(Xnew), bool)
    for d in np.unique(drv):
        tr, te = drv != d, dnew == d
        f = fit(np.nan_to_num(X)[tr], y[tr].astype(float), 1e-2)
        s = f(np.nan_to_num(Xnew)[te])
        p[te], lab[te] = 1 / (1 + np.exp(-s)), s > equal(f(np.nan_to_num(X)[tr]), y[tr])
    return p, lab


def main():
    w, trips = tables()
    X, y, drv = inputs(w, trips, NOW), (w["label"] == "aggressive").to_numpy(), w["driver"].to_numpy()
    a = pd.read_csv(os.path.join(DATA_DIR, "state_vector_windows.csv"))[["trip", "driver", "label", "end", "score"]]    # with drowsy trips
    A = inputs(a, trips, NOW)
    p, lab = label(X, y, drv, A, a["driver"].to_numpy())
    own = label(X, y, drv, X, drv)[1]
    print(f"AI_opt with memory on its {len(w)} minutes: {100 * bal(own, y):.1f}%")
    both = a.assign(new=lab).merge(w.assign(old=own)[["trip", "end", "old"]], on=["trip", "end"])
    print("minutes in both tables", len(both), "| labels that changed", int((both["new"] != both["old"]).sum()))
    on = np.zeros((len(a), 4), bool)
    for d in np.unique(drv):
        te = (a["driver"] == d).to_numpy()
        on[te] = signals(A[te]) > levels(X[(drv != d) & ~y])
    t = pd.concat([a.assign(probability=p, aggressive=lab), pd.DataFrame(on, columns=STATES)], axis=1)
    r = t.groupby("label")[list(STATES)].mean().T[["normal", "drowsy", "aggressive"]]
    r["any"] = np.nan
    r.loc["at least one"] = [on[(a["label"] == c).to_numpy()].any(1).mean() for c in ("normal", "drowsy", "aggressive")] + [np.nan]
    r.drop(columns="any").rename_axis("state").to_csv(os.path.join(DATA_DIR, "ai_opt_states.csv"))
    print((100 * r.drop(columns="any")).round(1).to_string())
    print("levels", levels(X[~y]).round(3), "| states per minute", np.bincount(on.sum(1)) / len(on))
    v = pd.DataFrame(signals(A), columns=[f"input: {q}" for q in STATES])
    lv = pd.DataFrame([levels(X[(drv != d) & ~y]) for d in a["driver"]], columns=[f"level: {q}" for q in STATES])
    x = pd.concat([t, v, lv], axis=1)
    x = pd.concat([x[(x["driver"] == d) & (x["label"] == c) & (x["end"] == e) & x["trip"].str.contains(r)] for d, c, e, r in EXAMPLE])
    x.round(4).to_csv(os.path.join(DATA_DIR, "ai_opt_states_examples.csv"), index=False)
    print(x.drop(columns=["trip"]).round(3).T.to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
