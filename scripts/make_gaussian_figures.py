"""
Figures for the two "no cut-offs" slides, from data/gaussian_traces.csv.gz and data/irl_continuous_cars.csv.

    python scripts/make_gaussian_figures.py
writes results/figures/pres_gaussian.png, results/figures/pres_irl.png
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
from paths import DATA_DIR, FIG_DIR  # noqa: E402
from make_presentation_figures import BLUE, GOLD, GREY, INK, MAROON, save  # noqa: E402

Z90 = 1.645
COLORS = {"PPO Gaussian": MAROON, "direct (NLL)": GOLD, "formula + calibration": GREY}


def gaussian():
    tr = pd.read_csv(os.path.join(DATA_DIR, "gaussian_traces.csv.gz"))
    ppo = tr[(tr["method"] == "PPO Gaussian") & (tr["seed"] == tr.loc[tr["method"] == "PPO Gaussian", "seed"].min())]
    full = ppo.groupby("car")["seconds"].max()
    cars = ppo[ppo["car"].isin(full[full >= 60].index) & (ppo["seconds"] == 60)]
    picks = [cars.iloc[(cars["z"] - q).abs().argsort().iloc[0]]["car"] for q in (0.15, 0.5, 0.85)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for car, col in zip(picks, (BLUE, GOLD, MAROON)):
        g = ppo[ppo["car"] == car].sort_values("seconds")
        a1.fill_between(g["seconds"], (g["mu"] - Z90 * g["sigma"]).clip(0, 1), (g["mu"] + Z90 * g["sigma"]).clip(0, 1),
                        color=col, alpha=0.18, lw=0)
        a1.plot(g["seconds"], g["mu"], color=col, lw=2.4)
        a1.axhline(g["z"].iloc[0], color=col, ls="--", lw=1.3)
    a1.set_xlim(1, 60)
    a1.set_ylim(0, 1)
    a1.set_xlabel("seconds watched")
    a1.set_ylabel("aggressiveness (0 calm, 1 aggressive)")
    a1.set_title("Three test drivers: guess μ, 90% band, true z (dashed)")
    m = tr[tr["method"] != "direct (NLL)"].groupby(["method", "seconds"])["sigma"].mean().reset_index()
    for meth, g in m.groupby("method"):
        a2.plot(g["seconds"], g["sigma"], color=COLORS.get(meth, INK), lw=2.4, label=meth)
    a2.set_xlim(1, 60)
    a2.set_ylim(0, None)
    a2.set_xlabel("seconds watched")
    a2.set_ylabel("mean σ (spread)")
    a2.set_title("Uncertainty shrinks with time")
    a2.legend(frameon=False, fontsize=10)
    save(fig, "gaussian")


def irl():
    r = pd.read_csv(os.path.join(DATA_DIR, "irl_continuous_cars.csv"))
    te = r[r["seed"] >= 7]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    g = te.groupby("info_bin").agg(info=("informative", "median"), sigma=("sigma", "mean"))
    g["spearman"] = [h["mu"].rank().corr(h["z"].rank()) for _, h in te.groupby("info_bin")]
    a1.plot(g["info"], g["sigma"], "o-", color=MAROON, lw=2.4, ms=8, label="band half-width σ")
    a1.set_xlabel("decisions taken while following a car")
    a1.set_ylabel("σ (spread of the estimate)", color=MAROON)
    a1.set_ylim(0, 0.3)
    b1 = a1.twinx()
    b1.plot(g["info"], g["spearman"], "s--", color=BLUE, lw=2, ms=7)
    b1.set_ylabel("rank correlation with true z", color=BLUE)
    b1.set_ylim(0.4, 0.8)
    b1.spines["right"].set_visible(True)
    a1.set_title("More informative decisions, tighter and better")
    s = te.sample(min(70, len(te)), random_state=0).sort_values("z")
    a2.errorbar(s["z"], s["mu"], yerr=Z90 * s["sigma"], fmt="o", ms=4, color=MAROON, ecolor="#D9B8BE", elinewidth=1.4)
    a2.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1.2)
    a2.set_xlim(0, 1)
    a2.set_ylim(-0.1, 1.1)
    a2.set_xlabel("true aggressiveness z")
    a2.set_ylabel("inverse RL estimate μ ± 90% band")
    a2.set_title("70 test drivers")
    save(fig, "irl")


if __name__ == "__main__":
    gaussian()
    irl()
    print("written", FIG_DIR)
