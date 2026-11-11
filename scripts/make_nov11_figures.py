"""
Figures for the 11 Nov deck (reward, US to Germany to Beirut), from data/beirut_*.csv and data/german_real.csv.

    python scripts/make_nov11_figures.py
writes results/figures/pres_beirut_ranking.png, pres_beirut_accuracy.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from make_presentation_figures import BLUE, GOLD, GREY, INK, MAROON, save  # noqa: E402

WORLDS = ["other roads (SUMO, US calibrated)", "German autobahn (SUMO)", "Beirut (SUMO)"]
SHORT = ["US-style\nroads", "German\nautobahn", "Beirut"]


def ranking():
    t = pd.read_csv(os.path.join(DATA_DIR, "beirut_transfer.csv"))
    f = t[t["kind"] == "formula"]
    c = pd.read_csv(os.path.join(DATA_DIR, "beirut_cutoffs.csv")).set_index("world").loc[WORLDS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(3)
    for k, (form, col) in enumerate((("reference", BLUE), ("extended", GOLD))):
        v = f[f["formula"] == form].set_index("world").loc[WORLDS, "auc_A_vs_N"].to_numpy()
        b = a1.bar(x + (k - 0.5) * 0.36, v, 0.34, color=col, label=f"{form} formula")
        for r, val in zip(b, v):
            a1.text(r.get_x() + r.get_width() / 2, val + 0.005, f"{val:.2f}", ha="center", fontsize=11, fontweight="bold")
    a1.set_xticks(x, SHORT)
    a1.set_ylim(0.7, 0.97)
    a1.set_ylabel("AUC, aggressive vs normal")
    a1.set_title("Ranking travels: same formula, no refit")
    a1.legend(frameon=False, fontsize=10, loc="upper left")
    for k, (t_, col) in enumerate((("conservative", GREY), ("normal", BLUE), ("aggressive", MAROON))):
        v = c[f"median_score_{t_}"].to_numpy()
        a2.bar(x + (k - 1) * 0.26, v, 0.24, color=col, label=t_)
    a2.axhline(27.5, color=INK, ls="--", lw=1.4)
    a2.text(2.45, 28.2, "cut-off 27.5", ha="right", fontsize=10)
    a2.set_xticks(x, SHORT)
    a2.set_ylabel("median score (0 to 100)")
    a2.set_title("Cut-off does not: Beirut scores sit far below it")
    a2.set_ylim(0, 40)
    a2.legend(frameon=False, fontsize=10, loc="upper left", ncol=3)
    save(fig, "beirut_ranking")


def accuracy():
    t = pd.read_csv(os.path.join(DATA_DIR, "beirut_transfer.csv"))
    c = pd.read_csv(os.path.join(DATA_DIR, "beirut_cutoffs.csv")).set_index("world").loc["Beirut (SUMO)"]
    a = t[t["kind"] == "agent"].set_index("agent")["balanced_acc"]
    names = ["formula, fixed cut-offs", "formula, local cut-offs", "agent, plain inputs\n(never saw Beirut)",
             "agent, relative inputs\n(never saw Beirut)", "agent, relative inputs\n+ Beirut training",
             "agent trained on\nBeirut only"]
    vals = [c["balanced_fixed_cutoffs"], c["balanced_local_cutoffs"], a.filter(like="A_naive").iloc[0],
            a.filter(like="B_relative").iloc[0], a.filter(like="B + Beirut").iloc[0], a.filter(like="Beirut only").iloc[0]]
    cols = [GREY, BLUE, GREY, BLUE, MAROON, GOLD]
    fig, ax = plt.subplots(figsize=(12, 6.2))
    b = ax.bar(names, vals, color=cols, width=0.62)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{100 * v:.0f}%", ha="center", fontsize=12, fontweight="bold")
    ax.axhline(1 / 3, color=INK, ls=":", lw=1.2)
    ax.text(5.4, 1 / 3 + 0.01, "guessing (33%)", ha="right", fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_ylabel("balanced accuracy, 3 classes")
    ax.set_title("Beirut test drivers (seeds 7 to 9): labels need local calibration")
    ax.tick_params(axis="x", labelsize=10)
    save(fig, "beirut_accuracy")


if __name__ == "__main__":
    ranking()
    accuracy()
