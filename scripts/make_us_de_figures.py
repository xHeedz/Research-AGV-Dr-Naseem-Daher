"""
Figures for the US to Germany and reward knobs deck, from data/us_to_german*.csv, data/knob_agent.csv and the tracks
of scripts/us_to_german.py.

    python scripts/make_us_de_figures.py [--knobs-only]
writes results/figures/pres_usde_speeds.png, pres_usde_auc.png, pres_usde_weights.png, pres_knob_sweeps.png
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from make_presentation_figures import BLUE, GOLD, GREY, INK, MAROON, save  # noqa: E402

GREEN = "#6A9E77"


def speeds():
    import us_to_german as U
    src = {"US real (NGSIM US-101, I-80)": pd.concat([U.tracks("US-101"), U.tracks("I-80")]),
           "US-style SUMO roads": U.tracks("SUMO US-style"), "Germany (highD)": U.tracks("highD")}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    bins = np.arange(0, 181, 5)
    for (name, d), col in zip(src.items(), (BLUE, GOLD, MAROON)):
        ax.hist(d["speed_kmh"], bins=bins, density=True, alpha=0.55, color=col, label=f"{name}: median {d['speed_kmh'].median():.0f} km/h")
    ax.set_xlabel("mean speed of a car over its first half (km/h)")
    ax.set_ylabel("share of cars")
    ax.set_yticks([])
    ax.set_title("The US recordings are traffic jams; German cars drive faster than any of them")
    ax.legend(frameon=False, fontsize=10)
    save(fig, "usde_speeds")


def aucs():
    r = pd.read_csv(os.path.join(DATA_DIR, "us_to_german.csv"))
    order = ["reference terms (v)", "speed squared (v²)", "speed cubed (v³)", "KAN shapes (v³, |a|)",
             "flow instead of speed", "speed + flow", "speed + flow + context"]
    labels = ["v (today)", "v²", "v³", "v³, |a|\n(KAN)", "flow\ninstead of v", "v + flow", "v + flow\n+ context"]
    fits = [("US real (NGSIM) -> DE", "fitted on US real only", BLUE), ("US real + SUMO US-style -> DE",
            "fitted on US real + US-style SUMO", GOLD), ("DE -> DE (highD)", "fitted on Germany (ceiling)", GREY)]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(order))
    for k, (fit, lab, col) in enumerate(fits):
        v = [r[(r["features"] == f) & (r["fit"] == fit)]["highD"].iloc[0] for f in order]
        b = ax.bar(x + (k - 1) * 0.27, v, 0.25, color=col, label=lab)
        if k < 2:
            for rr, val in zip(b, v):
                ax.text(rr.get_x() + rr.get_width() / 2, val + 0.004, f"{val:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("AUC on German test cars (highD)")
    ax.set_title("Trained in the US, tested in Germany: predict who breaks a rule later")
    ax.legend(frameon=False, fontsize=10, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    save(fig, "usde_auc")


def weights():
    w = pd.read_csv(os.path.join(DATA_DIR, "us_to_german_weights.csv"))
    w = w[w["features"] == "speed + flow + context"].set_index("fitted_on")
    terms = ["v1", "g", "flow", "lim", "queue", "fast", "v_fast", "l", "l_fast", "a2"]
    names = ["speed", "gap", "faster than\ntraffic", "over the\nlimit", "in a\nqueue", "fast\nlane", "speed ×\nfast lane",
             "lane\nwobble", "wobble ×\nfast lane", "accel²"]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    x = np.arange(len(terms))
    for k, (fit, lab, col) in enumerate((("US", "US real only", BLUE), ("US + SUMO", "US real + US-style SUMO", GOLD),
                                         ("highD", "Germany", MAROON))):
        ax.bar(x + (k - 1) * 0.27, w.loc[fit, terms].to_numpy(float), 0.25, color=col, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, names, fontsize=10)
    ax.set_ylabel("weight (standardized)")
    ax.set_title("What each data set teaches: with free flow, the US weights point the German way")
    ax.legend(frameon=False, fontsize=10)
    save(fig, "usde_weights")


def knob_sweeps():
    k = pd.read_csv(os.path.join(DATA_DIR, "knob_agent.csv"))
    auto = k[k["test"] == "autobahn"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    a = axes[0]
    s = auto[auto["part"] == "3 sweep wait_cost"].sort_values("knob_wait_cost")
    a.plot(s["seconds"], 100 * s["balanced_acc"], "o-", color=MAROON, lw=2.2, label="knob agent, wait cost turned")
    for c, x, y in zip(s["knob_wait_cost"], s["seconds"], 100 * s["balanced_acc"]):
        a.annotate(f"{c:g}", (x, y), xytext=(-8, 8) if c < 0.001 else (4, -12), textcoords="offset points", fontsize=8)
    for agent, mark, lab in (("fixed default", "s", "retrained, wait 0.002"), ("fixed wait 0.008", "D", "retrained, wait 0.008")):
        r = auto[auto["agent"] == agent].iloc[0]
        a.plot(r["seconds"], 100 * r["balanced_acc"], mark, color=BLUE, ms=9, label=lab)
    a.set_xlabel("seconds before deciding")
    a.set_ylabel("balanced accuracy (%)")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    a.set_title("wait cost: speed against accuracy", fontsize=12)
    a = axes[1]
    s = auto[auto["part"] == "3 sweep miss"].sort_values("knob_miss")
    a.plot(s["knob_miss"], 100 * s["acc_aggressive"], "o-", color=MAROON, lw=2.2, label="aggressive caught")
    a.plot(s["knob_miss"], 100 * s["acc_normal"], "s-", color=BLUE, lw=2.2, label="normal correct")
    a.plot(s["knob_miss"], 100 * s["acc_conservative"], "^-", color=GREY, lw=2.2, label="conservative correct")
    a.set_xlabel("miss penalty factor (knob)")
    a.set_ylabel("%")
    a.set_ylim(40, 100)
    a.legend(frameon=False, fontsize=9)
    a.set_title("miss penalty: small effect", fontsize=12)
    a = axes[2]
    for knob, col, lab in (("speed_x", MAROON, "speed weight ×"), ("lane_x", BLUE, "lane wobble weight ×")):
        s = auto[auto["part"] == f"3 sweep {knob}"].sort_values(f"knob_{knob}")
        a.plot(s[f"knob_{knob}"], 100 * s["balanced_acc"], "o-", color=col, lw=2.2, label=lab)
    a.set_xscale("log", base=2)
    a.set_xlabel("weight multiplier (knob)")
    a.set_ylabel("balanced accuracy (%)")
    a.set_ylim(70, 85)
    a.legend(frameon=False, fontsize=9)
    a.set_title("formula weights: small effect", fontsize=12)
    save(fig, "knob_sweeps")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if "--knobs-only" not in sys.argv:
        speeds()
        aucs()
        weights()
    if os.path.exists(os.path.join(DATA_DIR, "knob_agent.csv")):
        knob_sweeps()
