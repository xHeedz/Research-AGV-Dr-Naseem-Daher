"""
Figures for the 9 Nov deck (Dr. Daher's points), from data/drivesafe_*.csv and data/nov9_*.csv.

    python scripts/make_nov9_figures.py
writes results/figures/pres_ds_vs_ours.png, pres_pareto.png, pres_sensitivity.png, pres_countries.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR, FIG_DIR  # noqa: E402
from make_presentation_figures import BLUE, GOLD, GREY, INK, MAROON, save  # noqa: E402


def ds_vs_ours():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    names = ["DriveSafe\naggressive ratio", "DriveSafe\ntotal score", "our\nextended", "our\nreference"]
    vals = [0.992, 0.977, 0.909, 0.888]
    b = a1.bar(names, vals, color=[MAROON, MAROON, BLUE, BLUE], width=0.6)
    for r, v in zip(b, vals):
        a1.text(r.get_x() + r.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    a1.set_ylim(0.8, 1.01)
    a1.set_ylabel("AUC, aggressive vs normal")
    a1.set_title("Same 1,986 windows of 60 s (UAH)")
    mem = ["last 60 s", "2 min", "5 min", "10 min", "whole trip"]
    a2.plot(mem, [0.888, 0.937, 0.949, 0.951, 0.951], "o-", color=BLUE, lw=2.4, ms=8, label="our reference + memory")
    a2.plot(mem, [0.909, 0.948, 0.958, 0.959, 0.960], "s-", color=GOLD, lw=2.4, ms=7, label="our extended + memory")
    a2.axhline(0.992, color=MAROON, ls="--", lw=1.6, label="DriveSafe (0.992)")
    a2.set_ylim(0.86, 1.0)
    a2.set_xlabel("how much past the score remembers")
    a2.set_ylabel("AUC")
    a2.set_title("Memory closes two thirds of the gap")
    a2.legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "ds_vs_ours")


def pareto():
    w = pd.read_csv(os.path.join(DATA_DIR, "nov9_weights.csv"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    sc = a1.scatter(w["uah"], w["sumo"], c=w["criterion"], cmap="Greys", s=10, alpha=0.8)
    f = w[w["pareto"]].sort_values("uah")
    a1.plot(f["uah"], f["sumo"], "-o", color=MAROON, lw=2, ms=5, label="Pareto front (no weight beats it on both)")
    r = w[w["reference"]].iloc[0]
    a1.scatter([r["uah"]], [r["sumo"]], s=160, marker="*", color=GOLD, edgecolor=INK, zorder=5, label="chosen 0.25/0.35/0.30/0.10")
    bu, bs = w.loc[w["uah"].idxmax()], w.loc[w["sumo"].idxmax()]
    a1.annotate("best for real drivers\n0.10/0.80/0.05/0.05", (bu["uah"], bu["sumo"]), xytext=(-170, -75),
                textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "->", "color": INK})
    a1.annotate("best for SUMO\n0.30/0.20/0.40/0.10", (bs["uah"], bs["sumo"]), xytext=(-150, 5),
                textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "->", "color": INK})
    a1.set_xlabel("AUC on real drivers (UAH)")
    a1.set_ylabel("AUC on SUMO test drivers")
    a1.set_title("1,771 weight sets: no single winner")
    a1.set_ylim(0.55, 0.84)
    a1.set_xlim(0.6, 0.875)
    a1.legend(frameon=False, fontsize=9, loc="lower left")
    # non convex: criterion along the straight line between the two best corners
    G = w[["w_speed", "w_accel2", "w_prox2", "w_wave"]].to_numpy()
    p, q = G[bu.name], G[bs.name]
    ts = np.linspace(0, 1, 21)
    vals = []
    for t in ts:
        x = (1 - t) * p + t * q
        vals.append(w["criterion"].iloc[int(np.argmin(np.abs(G - x).sum(axis=1)))])
    a2.plot(ts, vals, "o-", color=MAROON, lw=2.2, ms=5)
    a2.set_xlabel("from best for real (0)  to  best for SUMO (1)")
    a2.set_ylabel("mean AUC (the fitting criterion)")
    a2.set_title("Not a smooth bowl: dips on the way, 4 separate peaks")
    save(fig, "pareto")


def sensitivity():
    s = pd.read_csv(os.path.join(DATA_DIR, "nov9_sensitivity.csv"))
    lab = {"speed_max": "speed scale 150 km/h", "accel_max": "accel scale 5 m/s²", "gap_max": "gap scale 50 m",
           "thw_max": "headway scale 3 s", "wave_max": "lane scale 1.5 m", "cutoff": "cut-off 27.5"}
    col = {"speed_max": MAROON, "accel_max": GOLD, "gap_max": BLUE, "thw_max": "#6A9E77", "wave_max": GREY, "cutoff": INK}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (k, t) in zip(axes, (("uah_AN", "Ranking, real drivers (AUC)"), ("test_AN", "Ranking, SUMO (AUC)"),
                                 ("uah_AN_balacc", "Labels, real drivers (balanced acc.)"))):
        for prm, g in s.groupby("parameter", sort=False):
            if prm == "cutoff" and not k.endswith("balacc"):
                continue
            ax.plot(g["scale"], g[k], "o-", color=col[prm], lw=2, ms=5, label=lab[prm])
        ax.axvline(1, color=GREY, lw=0.8, ls=":")
        ax.set_xlabel("parameter × (1 = today)")
        ax.set_title(t, fontsize=12)
    axes[0].set_ylim(0.7, 0.88)
    axes[1].set_ylim(0.7, 0.88)
    axes[2].set_ylim(0.45, 0.8)
    axes[2].legend(frameon=False, fontsize=9, loc="lower center")
    save(fig, "sensitivity")


def countries():
    c = pd.read_csv(os.path.join(DATA_DIR, "nov9_countries.csv"))
    c = c[~c["dataset"].str.startswith("SUMO")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    colors = [MAROON if "Spain" in d else BLUE if "USA" in d else GOLD if "Germany" in d else "#6A9E77" for d in c["dataset"]]
    b = ax.barh(c["dataset"], 100 * c["share_aggressive"], color=colors)
    for r, (sh, sp) in zip(b, zip(c["share_aggressive"], c["median_speed_kmh"])):
        ax.text(r.get_width() + 0.8, r.get_y() + r.get_height() / 2, f"{100 * sh:.0f}%   (median {sp:.0f} km/h)",
                va="center", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of windows over the cut-off 27.5 (same formula, same weights)")
    ax.set_title("A fixed cut-off reads the road, not the driver")
    save(fig, "countries")


if __name__ == "__main__":
    ds_vs_ours()
    pareto()
    sensitivity()
    countries()
    print("written", FIG_DIR)
