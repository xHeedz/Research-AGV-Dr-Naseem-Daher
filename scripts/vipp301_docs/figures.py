"""Figures of the final report, drawn from the result files in data/.   python scripts/vipp301_docs/figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "results", "figures", "report")
RED, GREY, LIGHT, INK, BLUE = "#8A1538", "#8C8C8C", "#C9C4C4", "#222222", "#2A78D6"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.spines.top": False, "mathtext.fontset": "stix",
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "text.color": INK})


def csv(n):
    return pd.read_csv(os.path.join(D, n + ".csv"))


def save(fig, n):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, n + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def hbar(labels, vals, colors, n, xlim, xlabel, fmt="{:.1f}", size=(7, 3.6), err=None):
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, xerr=err, error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for i, (yy, v) in enumerate(zip(y, vals)):
        ax.text(v + (err[1][i] if err is not None else 0) + (xlim[1] - xlim[0]) * 0.01, yy, fmt.format(v), va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    save(fig, n)


def grouped(groups, series, colors, n, ylim, ylabel, fmt="{:.2f}", size=(7, 3.5), rot=0):
    fig, ax = plt.subplots(figsize=size)
    k = len(series)
    w = 0.8 / k
    for j, (name, vals) in enumerate(series.items()):
        x = np.arange(len(groups)) + (j - (k - 1) / 2) * w
        ax.bar(x, vals, w * 0.94, color=colors[j], label=name)
        for a, b in zip(x, vals):
            ax.text(a, b + (ylim[1] - ylim[0]) * 0.01, fmt.format(b), ha="center", fontsize=10)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=rot)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=k, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=11)
    save(fig, n)


def boxes(rows, n, size=(8, 2.1)):
    """a left to right chain of boxes: [(title, text, highlighted)]"""
    fig, ax = plt.subplots(figsize=size)
    w = 1.0 / len(rows)
    for i, (t, s, hi) in enumerate(rows):
        ax.add_patch(FancyBboxPatch((i * w + 0.015, 0.1), w - 0.045, 0.8, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=RED if hi else "#F4F0F0", ec=RED, lw=1))
        c = "white" if hi else INK
        ax.text(i * w + w / 2 - 0.008, 0.72, t, ha="center", va="center", color=c, weight="bold", fontsize=12)
        ax.text(i * w + w / 2 - 0.008, 0.38, s, ha="center", va="center", color=c, fontsize=10.5)
        if i:
            ax.annotate("", (i * w + 0.015, 0.5), (i * w - 0.03, 0.5), arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    save(fig, n)


def main():
    boxes([("Data", "recordings\nand\nsimulation", False), ("Cleaning", "one row per\nsecond,\nfour rules", False),
           ("Four terms", "speed, accel.,\ngap, lane", False), ("Index", "0 to 100,\nreadable", True),
           ("AI$_{opt}$", "memory and\nrule cues", True), ("Label", "driver\nheld out", False)], "pipeline", (10.5, 2.1))
    boxes([("Observe", "state of the car\nthis second", False), ("PPO policy", "small neural\nnetwork", True),
           ("Action", "wait, or label the\ndriver and stop", False), ("Reward", "correct label, minus\nwaiting in danger", False)],
          "agent_loop", (8, 1.9))

    c = csv("shape_combos").sort_values("mean_of_tests", ascending=False)
    show = pd.concat([c.head(8), c.tail(1)])
    sup = {"0.5": "^{0.5}", "1": "", "2": "^2", "3": "^3", "4": "^4"}
    f = lambda s, v: s + sup[v.split("^")[1]]  # noqa: E731
    lab = [f"${f('v', r.speed)},\\ {f('a', r.accel)},\\ {f('g', r.gap)},\\ {f('l', r.lane)}$" for r in show.itertuples()]
    lab[-1] = "worst: " + lab[-1]
    hbar(lab, show["mean_of_tests"].tolist(), [RED] + [GREY] * 7 + [LIGHT], "shapes", (0.80, 0.86), "mean AUC of four tests",
         "{:.3f}", (7, 3.9))

    q = csv("ai_opt_confidence").set_index("model")
    m = ["AI_opt", "AI_opt, no memory", "DriveSafe last minute", "DriveSafe trip so far", "formula"]
    v = q.loc[m, "balanced_accuracy"] * 100
    err = np.array([v - q.loc[m, "ba_low"] * 100, q.loc[m, "ba_high"] * 100 - v])
    hbar([r"AI$_{opt}$ (last minute + 5 min memory)", r"AI$_{opt}$ without memory (last minute)", "DriveSafe, last minute",
          "DriveSafe, trip so far", "Formula alone (last minute)"], v.tolist(), [RED, RED, GREY, GREY, LIGHT], "drivesafe",
         (60, 104), "balanced accuracy (%), 95% interval over trips", "{:.1f}", (7, 3), err)

    a = csv("ai_opt_ablation")
    full = a["balanced_accuracy"][0]
    d = a[a["kind"] == "drop one"].assign(loss=lambda t: 100 * (full - t["balanced_accuracy"])).sort_values("loss", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d["loss"], color=[RED if x > 1 else LIGHT for x in d["loss"]], height=0.62)
    for yy, x in zip(y, d["loss"]):
        ax.text(x + (0.06 if x >= 0 else -0.06), yy, f"{x:.1f}", va="center", ha="left" if x >= 0 else "right")
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("without ", "") for s in d["variant"]])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-1.5, 3.6)
    ax.set_xlabel("balanced accuracy lost when removed (points)")
    save(fig, "ablation")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.1))
    mem = [60, 150, 300, 600, 1200]
    a1.plot([x / 60 for x in mem], [89.7, 89.9, 91.0, 91.3, 91.2], color=RED, marker="o", lw=2)
    a1.set(xlabel="memory time constant (minutes)", ylabel="balanced accuracy (%)", ylim=(84, 94))
    nz = csv("ai_opt_noise")
    for name, col, t in (("AI_opt", RED, r"AI$_{opt}$"), ("formula only", GREY, "formula alone")):
        s = nz[nz["model"] == name]["balanced_accuracy"] * 100
        a2.plot(nz["noise"].unique(), s, color=col, marker="o", lw=2)
        a2.text(2.0, s.iloc[2] + 1.6, t, ha="center")
    a2.set(xlabel="sensor noise added to every input", ylim=(70, 96))
    fig.tight_layout()
    save(fig, "sensitivity")

    o = csv("other_vehicles_summary")
    fu = csv("other_vehicles_fused")
    print(fu.head(14).to_string())
    roads = ["highway", "autobahn", "urban"]
    one = [float(o[(o.scenario == r) & (o["view"] == "ego_view")]["AUC_aggr_vs_normal"].iloc[0]) for r in roads]
    god = [float(o[(o.scenario == r) & (o["view"] == "god_view")]["AUC_aggr_vs_normal"].iloc[0]) for r in roads]
    grouped(roads, {"one ego car": one, "three or more egos": [0.92, 0.85, 0.96], "exact data (bound)": god}, [GREY, RED, LIGHT],
            "others", (0.5, 1.02), "AUC, aggressive against normal")

    g = csv("ai_opt_generalize")
    t = list(g["test"].unique())
    grouped(["SUMO\nhighway", "SUMO\nurban", "SUMO\nautobahn", "highD\n(Germany)"],
            {n: [float(g[(g.model == k) & (g.test == x)]["AUC"].iloc[0]) for x in t] for n, k in
             (("formula alone", "formula only"), (r"AI$_{opt}$", "AI_opt"), ("DriveSafe cues alone", "DriveSafe cues only"))},
            [RED, GREY, LIGHT], "transfer", (0.3, 1.05), "AUC, fitted on UAH only", size=(7.4, 3.5))

    r = csv("formula_road_cutoffs")
    grouped(r["road"].tolist(), {"cut off from UAH": (100 * r["balanced_accuracy_cut_uah"]).tolist(),
                                 "cut off of that road": (100 * r["balanced_accuracy_cut_road"]).tolist()}, [GREY, RED],
            "road_cutoffs", (40, 102), "balanced accuracy (%)", "{:.1f}")

    b = csv("brake_threshold")
    b = b[b["threshold_g"] >= 0.11]
    grouped([f"{x:g} g" for x in b["threshold_g"]], {"aggressive drivers": (100 * b["UAH_aggr_brakes_per_km_phone"]).tolist(),
            "normal drivers": (100 * b["UAH_normal_brakes_per_km_phone"]).tolist()}, [RED, GREY], "brakes", (0, 43),
            "harsh brakes per 100 km", "{:.1f}")

    u = csv("us_to_german")
    pick = [("reference terms (v)", "$v$"), ("speed squared (v²)", "$v^2$"), ("speed cubed (v³)", "$v^3$")]
    fits = [("US jams only", "US real (NGSIM) -> DE"), ("US jams and free flow", "US real + SUMO US-style -> DE"), ("fitted in Germany", "DE -> DE (highD)")]
    grouped([p[1] for p in pick], {n: [float(u[(u.features == p[0]) & (u["fit"] == k)]["highD"].iloc[0]) for p in pick] for n, k in fits},
            [GREY, RED, LIGHT], "us_germany", (0.6, 1.0), "AUC on highD")

    h, w = csv("ppo_after_cars"), csv("ppo_after_watched_mem_cars")
    print(h.columns.tolist())
    fig, ax = plt.subplots(figsize=(7, 3.2))
    sec = [x[x["test"].str.startswith("UAH")]["seconds"] for x in (h, w)]
    bins = np.arange(0.5, 62, 3)
    ax.hist(sec, bins=bins, color=[GREY, RED], label=["memory of the whole trip", "memory of watched seconds only"], rwidth=0.92)
    ax.set(xlabel="second at which the agent labels the driver (UAH, driver held out)", ylabel="cars")
    ax.legend(frameon=False)
    save(fig, "reward_hacking")

    k = [0, 1, 2, 5, 10]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(range(5), [84.0, 84.2, 85.3, 84.5, 83.4], color=RED, marker="o", lw=2)
    ax.plot(range(5), [80.8, 84.4, 84.2, 83.2, 82.3], color=GREY, marker="o", lw=2)
    ax.text(4.08, 83.5, "UAH", va="center")
    ax.text(4.08, 82.2, "highD", va="center")
    ax.set_xticks(range(5))
    ax.set_xticklabels(k)
    ax.set(xlabel=r"danger factor $\kappa$ in the reward", ylabel="balanced accuracy (%)", ylim=(78, 88), xlim=(-0.2, 4.6))
    save(fig, "kappa")


if __name__ == "__main__":
    main()
