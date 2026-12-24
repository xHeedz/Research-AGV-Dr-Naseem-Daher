"""
Figures of paper 1 (vector PDF) and the numbers that belong to them.

    python scripts/paper_figures.py [figure names]        e.g. python scripts/paper_figures.py weights roc

Outputs ../Papers/1 Explainable Index Across Countries/figures/*.pdf
        data/weights_final_shape.csv     AUC of all 1,771 weight sets for the final shapes (v^2, a, g^2, l)
        data/weights_without_driver.csv  the same search repeated without each UAH driver
        data/ablation_intervals.csv      balanced accuracy lost without one input, 95% intervals over whole trips
        data/paper_transfer_scores.csv   model score minus cut off per simulated car, unchanged and adapted
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR, ROOT as REPO_ROOT  # noqa: E402

OUT = os.path.join(REPO_ROOT, "..", "Papers", "1 Explainable Index Across Countries", "figures")
RED, GREY, LIGHT, INK = "#8A1538", "#7A7A7A", "#C9C4C4", "#222222"        # maroon: the figures of the final report
BLUE, ORANGE, GREEN, GOLD = "#1F66B0", "#D55E00", "#00916B", "#D9A400"      # the paper: told apart with colour blindness too
# the paper uses one colour per thing: speed blue, acceleration orange, closeness green, lane offset gold;
# aggressive drivers orange, other drivers blue; AI_opt blue, plain formula green, DriveSafe orange
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.7, "text.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "legend.fontsize": 8,
                     "pdf.fonttype": 42, "lines.linewidth": 1.4})
W = np.array([0.35, 0.15, 0.40, 0.10])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def store(d, name):
    d.to_csv(os.path.join(DATA_DIR, name + ".csv"), index=False)


def read(name):
    return pd.read_csv(os.path.join(DATA_DIR, name + ".csv"))


def closeness(s, v):
    """squared closeness for a gap s (m) at v (km/h), equation (gap)"""
    t = s / (v / 3.6)
    return 0.5 * np.where(s < 50, 1 - s / 50, 0) ** 2 + 0.5 * np.where(t < 3, 1 - t / 3, 0) ** 2


def overview():
    fig, ax = plt.subplots(figsize=(7.1, 2.0))

    def box(x, y, w, h, title, text, fill=False, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=color if fill else "white",
                                    ec=color, lw=1.0, mutation_aspect=3.4))
        c = "white" if fill else INK
        ax.text(x + w / 2, y + h - 0.085, title, ha="center", va="center", weight="bold", color=c, fontsize=8.6)
        ax.text(x + w / 2, y + (h - 0.13) / 2, text, ha="center", va="center", color=c, fontsize=7.8, linespacing=1.25)

    def arrow(a, b):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=8))
    box(0.00, 0.26, 0.15, 0.48, "Signals", "speed $v$, gap $s$,\nacceleration $a$,\nlane offset $y$")
    box(0.20, 0.26, 0.15, 0.48, "Four terms", "$\\hat v^2,\\ \\hat a,\\ \\hat g^2,\\ \\hat\\ell$\nfrom 0 to 1,\nunknown left out")
    box(0.40, 0.26, 0.15, 0.48, "Index", "weighted sum,\n0 to 100, read\nterm by term", True)
    box(0.62, 0.56, 0.16, 0.42, "$\\mathbf{AI}_{\\mathbf{opt}}$", "memory, rule cues:\na known fleet", True)
    box(0.62, 0.02, 0.16, 0.42, "Adapted index", "relative inputs, cut\noff: a new country", True, "#007A5A")
    box(0.84, 0.56, 0.16, 0.42, "When to label", "PPO agent: watch\none more second?")
    box(0.84, 0.02, 0.16, 0.42, "Label", "United States,\nGermany, India", color="#007A5A")
    arrow((0.15, 0.5), (0.20, 0.5))
    arrow((0.35, 0.5), (0.40, 0.5))
    for y in (0.77, 0.23):
        ax.plot([0.55, 0.585, 0.585], [0.5, 0.5, y], color=INK, lw=0.8)
        arrow((0.585, y), (0.62, y))
        arrow((0.78, y), (0.84, y))
    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(0, 1)
    ax.axis("off")
    save(fig, "overview")


def terms():
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.65), sharey=True, gridspec_kw={"wspace": 0.12})
    v = np.linspace(0, 180, 300)
    ax[0].plot(v, 35 * np.minimum(v / 150, 1) ** 2, color=BLUE)
    ax[0].set_xlabel("speed $v$ (km/h)")
    ax[0].set_xticks([0, 50, 100, 150])
    a = np.linspace(-7, 7, 300)
    ax[1].plot(a, 15 * np.minimum(np.abs(a) / 5, 1), color=ORANGE)
    ax[1].text(-3.6, 17.5, "braking", ha="center", fontsize=8)
    ax[1].text(3.6, 17.5, "speeding up", ha="center", fontsize=8)
    ax[1].set_xlabel("acceleration $a$ (m/s$^2$)")
    s = np.linspace(0, 110, 400)
    for speed, c, ls in ((130, "#00513B", "-"), (80, GREEN, "--"), (30, "#4DB899", ":")):
        ax[2].plot(s, 40 * closeness(s, speed), color=c, ls=ls, label=f"{speed} km/h")
    ax[2].legend(handlelength=1.8, loc="upper right", borderpad=0)
    ax[2].set_xlabel("gap $s$ (m)")
    y = np.linspace(-2, 2, 300)
    ax[3].plot(y, 10 * np.minimum(np.abs(y) / 1.5, 1), color=GOLD)
    ax[3].set_xlabel("lane offset $y$ (m)")
    ax[0].set_ylabel("points in the index")
    ax[0].set_ylim(0, 41)
    save(fig, "terms")


def surface():
    s, v = np.meshgrid(np.linspace(2, 80, 400), np.linspace(20, 150, 400))
    z = 35 * np.minimum(v / 150, 1) ** 2 + 15 * 0.8 / 5 + 40 * closeness(s, v) + 10 * 0.3 / 1.5
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#C6DBEF", "#5B9BD0", BLUE, "#0A2A52"])
    m = ax.contourf(s, v, z, levels=np.arange(0, 81, 5), cmap=cmap)
    c = ax.contour(s, v, z, levels=[15, 25, 35, 45, 55], colors="#444444", linewidths=0.5)
    ax.clabel(c, fmt="%d", fontsize=7, manual=[(70, 83), (72, 112), (70, 133)])
    ax.plot(s[0], 3.6 * s[0] / 1.0, color=INK, lw=0.9, ls="--")
    ax.text(20.5, 60, "headway 1 s", fontsize=7.5, rotation=59, ha="center", va="center",
            path_effects=[withStroke(linewidth=2.5, foreground="#C6DBEF")])
    ax.annotate("", (55, 110), (20, 110), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
    for x, lab, dx in ((20, "42.6", -2), (55, "26.4", 2)):
        ax.plot(x, 110, "o", color="white", mec=INK, ms=4.5)
        ax.text(x + dx * (dx < 0), 110 + 6 * (dx > 0), lab, ha="right" if dx < 0 else "center", va="center" if dx < 0 else "bottom", fontsize=8.5,
                weight="bold", color="white" if dx < 0 else INK)
    ax.set_ylim(20, 150)
    ax.set_xlabel("gap to the car ahead $s$ (m)")
    ax.set_ylabel("speed $v$ (km/h)")
    b = fig.colorbar(m, ax=ax, ticks=[0, 20, 40, 60, 80], pad=0.02)
    b.set_label("index")
    b.outline.set_linewidth(0.4)
    save(fig, "surface")


def weights():
    from daher_nov9 import load
    from fit_reference_weights import auc_cols, scores_all
    from shape_combos import GRID, pairs, windows
    if not os.path.exists(os.path.join(DATA_DIR, "weights_final_shape.csv")):
        u, p = load()
        wu, wp = windows(u), windows(p)
        fit, cols = wp[wp["group"].astype(int) <= 6], ["v2", "a1", "c2", "l1"]
        A = [auc_cols(scores_all(T, GRID), y) for T, y, _ in (pairs(wu, "aggressive", "normal", cols), pairs(fit, "aggressive", "normal", cols),
                                                             pairs(fit, "normal", "conservative", cols))]
        d = pd.DataFrame(np.c_[GRID, np.array(A).T], columns=["speed", "accel", "gap", "lane", "uah", "sim_an", "sim_nc"])
        d["simulated"] = (d["sim_an"] + d["sim_nc"]) / 2
        d["mean"] = (d["uah"] + d["sim_an"] + d["sim_nc"]) / 3
        a, b = d["uah"].to_numpy(), d["simulated"].to_numpy()
        d["pareto"] = [not ((a >= x) & (b >= y) & ((a > x) | (b > y))).any() for x, y in zip(a, b)]
        G = (GRID * 20).round().astype(int)
        where = {tuple(g): i for i, g in enumerate(G)}
        m = d["mean"].to_numpy()

        def peak(i):
            for j in range(4):
                for k in range(4):
                    g = G[i].copy()
                    g[j] += 1
                    g[k] -= 1
                    if j != k and tuple(g) in where and m[where[tuple(g)]] > m[i]:
                        return False
            return True
        d["peak"] = [peak(i) for i in range(len(d))]
        store(d, "weights_final_shape")
    if not os.path.exists(os.path.join(DATA_DIR, "weights_without_driver.csv")):       # does the choice hang on one driver?
        u, p = load()
        T, y, who = pairs(windows(u), "aggressive", "normal", ["v2", "a1", "c2", "l1"])
        sim, rows = read("weights_final_shape")[["sim_an", "sim_nc"]].to_numpy().sum(1), []
        for k in np.unique(who):
            q = (auc_cols(scores_all(T[who != k], GRID), y[who != k]) + sim) / 3
            rows.append([k, *GRID[int(np.nanargmax(q))], np.nanmax(q)])
        store(pd.DataFrame(rows, columns=["left_out", "speed", "accel", "gap", "lane", "mean"]), "weights_without_driver")
    print(read("weights_without_driver").round(4).to_string(index=False))
    d = read("weights_final_shape")
    chosen = d[(d[["speed", "accel", "gap", "lane"]].round(2) == W).all(axis=1)].iloc[0]
    print("weights: best on UAH", d.loc[d["uah"].idxmax()].iloc[:8].astype(float).round(3).to_dict())
    print("best simulated", d.loc[d["simulated"].idxmax()].iloc[:8].astype(float).round(3).to_dict())
    print("chosen", chosen.iloc[:9].astype(float).round(4).to_dict(), "| rank", int((d["mean"] > chosen["mean"]).sum()) + 1, "| within 0.01 of the best:",
          int((d["mean"] > d["mean"].max() - 0.01).sum()), "| Pareto", int(d["pareto"].sum()), "| peaks", int(d["peak"].sum()))
    near = d[d["mean"] > d["mean"].max() - 0.01][["speed", "accel", "gap", "lane"]]
    print("range within 0.01:", near.agg(["min", "max"]).round(2).to_dict())
    sets = {"speed only": (1, 0, 0, 0), "acceleration only": (0, 1, 0, 0), "closeness only": (0, 0, 1, 0), "lane offset only": (0, 0, 0, 1),
            "equal weights": (.25, .25, .25, .25)}
    simple = {n: d[(d[["speed", "accel", "gap", "lane"]].round(2) == list(w)).all(axis=1)].iloc[0] for n, w in sets.items()}
    simple.update({"best for UAH": d.loc[d["uah"].idxmax()], "best in simulation": d.loc[d["simulated"].idxmax()], "chosen": chosen})
    for n, x in simple.items():
        print(f"{n:20s}", x[["speed", "accel", "gap", "lane", "uah", "sim_an", "sim_nc", "mean"]].astype(float).round(3).tolist())
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(d["simulated"], d["uah"], s=5, color="#A9C4DF", lw=0, label="1,771 weight sets", rasterized=True)
    f = d[d["pareto"]].sort_values("simulated")
    ax.plot(f["simulated"], f["uah"], color=BLUE, lw=1.4, label="Pareto front")
    b = np.array([0.5, 0.9])
    ax.plot(b, 3 * chosen["mean"] - 2 * b, color=ORANGE, lw=1, ls="--", label=f"same mean as chosen ({chosen['mean']:.3f})")
    for n, dx, dy, ha in (("best for UAH", 0, 0.014, "center"), ("equal weights", -0.012, -0.004, "right"), ("best in simulation", -0.045, -0.03, "center"),
                          ("closeness only", 0.0, -0.03, "center")):
        ax.plot(simple[n]["simulated"], simple[n]["uah"], "o", color=INK, ms=3.6, zorder=4)
        ax.text(simple[n]["simulated"] + dx, simple[n]["uah"] + dy, n, ha=ha, va="center" if ha == "right" else "baseline", fontsize=7.6,
                path_effects=[withStroke(linewidth=2, foreground="white")], zorder=5)
    ax.plot(chosen["simulated"], chosen["uah"], "D", color=ORANGE, ms=6.5, zorder=6, label="chosen weights")
    ax.set_xlabel("AUC, simulated drivers")
    ax.set_ylabel("AUC, UAH drivers")
    ax.set_xlim(0.5, 0.88)
    ax.set_ylim(0.5, 0.92)
    ax.legend(loc="lower right", handletextpad=0.5, fontsize=7.4, bbox_to_anchor=(1.02, -0.02))
    save(fig, "weights")


def home():
    """scores and labels of unseen UAH drivers for every method, windows of 60 s"""
    from constants_audit import NOW, held_out, inputs, tables
    w, trips = tables()
    y, drv = (w["label"] == "aggressive").to_numpy(), w["driver"].to_numpy()
    X = inputs(w, trips, NOW)
    return w, y, drv, X, held_out


def roc():
    from drivesafe_compare import auc
    w, y, drv, X, held_out = home()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name, s, c, ls in ((r"$\mathrm{AI_{opt}}$", held_out(X, y, drv, "AI_opt", 1e-2)[0], BLUE, "-"),
                           ("DriveSafe, last minute", w["win_aggr"].to_numpy(float), ORANGE, "--"),
                           ("plain formula", held_out(X, y, drv, "formula", 1e-2)[0], GREEN, "-.")):
        o = np.argsort(-s, kind="stable")
        last = np.r_[np.diff(s[o]) != 0, True]
        t, f = np.r_[0, (np.cumsum(y[o]) / y.sum())[last]], np.r_[0, (np.cumsum(~y[o]) / (~y).sum())[last]]
        print("roc", name, round(auc(s, y), 4), "area", round(np.trapz(t, f), 4))
        ax.plot(f, t, color=c, ls=ls, label=f"{name}, AUC {auc(s, y):.3f}")
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=0.8)
    ax.set_xlabel("normal windows flagged by mistake")
    ax.set_ylabel("aggressive windows caught")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    save(fig, "roc")


def ablation():
    from constants_audit import bal
    names = {"without memory": 4, "without headway below 0.5 s": 6, "without acceleration": 1, "without harsh brakes": 7, "without over the limit": 5,
             "without harsh accelerations": 8, "without lane offset": 3, "without closeness": 2, "without speed": 0}
    if not os.path.exists(os.path.join(DATA_DIR, "ablation_intervals.csv")):
        w, y, drv, X, held_out = home()
        t, rng = w["trip"].to_numpy(), np.random.default_rng(0)
        where, kind = {k: np.flatnonzero(t == k) for k in np.unique(t)}, [np.unique(t[y]), np.unique(t[~y])]
        B = [np.concatenate([where[k] for c in kind for k in rng.choice(c, len(c))]) for _ in range(2000)]
        full, rows = held_out(X, y, drv, "AI_opt", 1e-2)[1], []
        sets = {k: [v] for k, v in names.items()}
        sets.update({"four terms only": [4, 5, 6, 7, 8], "four cues only": [0, 1, 2, 3, 4]})
        for name, off in sets.items():
            Z = X.copy()
            Z[:, off] = 0.0                                   # a constant input has no weight; the terms stay known for the formula
            p = held_out(Z, y, drv, "AI_opt", 1e-2)[1]
            d = [bal(full[i], y[i]) - bal(p[i], y[i]) for i in B]
            rows.append({"variant": name, "balanced_accuracy": bal(p, y), "loss": bal(full, y) - bal(p, y), "low": np.percentile(d, 2.5),
                         "high": np.percentile(d, 97.5)})
        store(pd.DataFrame(rows), "ablation_intervals")
    d = read("ablation_intervals")
    print((d.set_index("variant") * 100).round(1).to_string())
    d = pd.concat([d.iloc[9:], d.iloc[:9].sort_values("loss", ascending=False)])
    for size, out, k, main in (((3.4, 2.5), os.path.join(OUT, "ablation.pdf"), 1.0, BLUE),
                         ((5.2, 3.7), os.path.join(REPO_ROOT, "scripts", "vipp301_docs", "tex", "fig", "ablation_report.png"), 1.45, RED)):
        with plt.rc_context({"font.size": 8.5 * k}):
            fig, ax = plt.subplots(figsize=size)
            yy = np.arange(len(d))[::-1] + np.r_[[0.6] * 2, [0] * 9]
            col = [main if a > 0 else GREY for a in d["low"]]
            ax.hlines(yy, 100 * d["low"], 100 * d["high"], color=col, lw=1.4 * k)
            ax.scatter(100 * d["loss"], yy, color=col, s=16 * k, zorder=3)
            ax.axvline(0, color=INK, lw=0.7)
            ax.set_yticks(yy)
            ax.set_yticklabels(d["variant"])
            ax.set_xlabel("balanced accuracy lost (points, 95% interval)")
            fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)


def decision():
    d = read("decision_time")
    a = read("ppo_ai_opt")
    a = a[(a["at_least"] == 5) | (a["deadline"] != 60)]               # the final agent stands for the deadline of 60 s
    for size, out, k, main, second in (((3.4, 2.5), os.path.join(OUT, "decision time.pdf"), 1.0, BLUE, GREEN),
                         ((6.3, 3.3), os.path.join(REPO_ROOT, "scripts", "vipp301_docs", "tex", "fig", "decision_time.png"), 1.3, RED, GREY)):
        with plt.rc_context({"font.size": 8.5 * k, "legend.fontsize": 7.8 * k}):
            fig, ax = plt.subplots(figsize=size)
            for m, lab, c, ls in (("AI_opt(n) + jerk", r"$\mathrm{AI_{opt}}(n)$ with jerk", main, "-"), ("index", "plain formula", second, "--")):
                q = d[d["model"] == m]
                ax.plot(q["seconds"], 100 * q["balanced_accuracy"], color=c, ls=ls, marker="o", ms=2.6 * k, lw=1.4 * k, label=lab)
                if c == main:
                    ax.fill_between(q["seconds"], 100 * q["low"], 100 * q["high"], color=main, alpha=0.10, lw=0)
            ax.plot(a["seconds"], 100 * a["balanced_accuracy"], "D", color=INK, ms=4.6 * k, ls="none", label="PPO agent, mean watching time")
            ax.set_xscale("log")
            ax.set_xticks([3, 5, 10, 20, 30, 60, 120, 180])
            ax.set_xticklabels(["3", "5", "10", "20", "30", "60", "120", "180"])
            ax.minorticks_off()
            ax.set_ylim(65, 100)
            ax.set_xlabel("seconds watched $n$ (log scale)")
            ax.set_ylabel("balanced accuracy (%)")
            ax.legend(loc="lower right")
            fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)


def shift():
    if not os.path.exists(os.path.join(DATA_DIR, "paper_transfer_scores.csv")):
        import transfer_three_countries as t
        cars, out = t.relative(t.load(120)), []
        R = [c + "_r" for c in t.INPUTS]
        us = cars[(cars["country"] == "US") & cars["group"].isin(t.FIT)]
        w0 = t.logit_fit(us[t.INPUTS].to_numpy(), us["y"].to_numpy())
        c0 = t.best_cut(t.logit(w0, us[t.INPUTS].to_numpy()), us["y"].to_numpy())
        for scen in ("highway_medium", "autobahn_medium", "india_medium"):
            g = cars[cars["scen"] == scen]
            loc, e = g[g["group"].isin(t.FIT)], g[g["group"].isin(t.FINAL)]
            both = pd.concat([us, loc]) if scen[0] != "h" else us
            rw = np.r_[np.full(len(us), 1 / len(us)), np.full(len(loc), 1 / len(loc))] if scen[0] != "h" else None
            w3 = t.logit_fit(both[R].to_numpy(), both["y"].to_numpy(), rw=rw)
            c3 = t.best_cut(t.logit(w3, loc[R].to_numpy()), loc["y"].to_numpy())
            for lev, s in (("L0", t.logit(w0, e[t.INPUTS].to_numpy()) - c0), ("L3", t.logit(w3, e[R].to_numpy()) - c3)):
                print(scen, lev, "balanced accuracy", round(t.balanced(e["y"].to_numpy(), s, 0)[0], 4))
                out.append(pd.DataFrame({"road": scen, "level": lev, "aggressive": e["y"].to_numpy(), "score": s}))
        store(pd.concat(out), "paper_transfer_scores")
    d = read("paper_transfer_scores")
    fig, ax = plt.subplots(3, 1, figsize=(3.4, 3.1), sharex=True, gridspec_kw={"hspace": 0.28})
    bins = np.arange(-9, 9.01, 0.4)
    for x, (road, lev, title) in zip(ax, (("highway_medium", "L0", "United States, highway: the model at home"), ("india_medium", "L0", "India, arterial: applied unchanged (L0)"),
                                          ("india_medium", "L3", "India, arterial: adapted (L3)"))):
        g = d[(d["road"] == road) & (d["level"] == lev)]
        for lab, c, al in ((0, BLUE, 0.6), (1, ORANGE, 0.7)):
            x.hist(g["score"][g["aggressive"] == lab].clip(-8.9, 8.9), bins, density=True, color=c, alpha=al, label=["other drivers", "aggressive"][lab])
        x.axvline(0, color=INK, lw=1, ls="--")
        x.set_yticks([])
        x.spines["left"].set_visible(False)
        x.set_title(title, fontsize=8.5, loc="left", pad=2)
    ax[0].legend(loc="upper left", handlelength=1.1, bbox_to_anchor=(0, 0.98))
    ax[0].text(0.15, 0.97 * ax[0].get_ylim()[1], " labelled aggressive", fontsize=7.5, va="top")
    ax[2].set_xlabel("model score minus cut off")
    save(fig, "shift")


def countries():
    d = read("transfer_three_countries")
    d = d[(d["T"] == 120) & (d["model"] == "index + cues") & (d["split"] == "final test")]
    order = [("highway_low", "Highway, light"), ("highway_medium", "Highway, medium"), ("jam_jam", "Jam"), ("merge_medium", "Merge"), ("urban_medium", "Intersection"),
             ("roundabout_medium", "Roundabout"), ("weather_medium", "Bad weather"), ("autobahn_medium", "Autobahn (Germany)"), ("india_medium", "Arterial (India)"),
             ("indiajn_medium", "Junction (India)")]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    y = np.arange(10)[::-1] + np.r_[[0.9] * 7, 0.45, 0, 0]
    v = {lev: np.array([100 * d[(d["scenario"] == s) & (d["level"] == lev)]["balanced_acc"].iloc[0] for s, _ in order]) for lev in ("L0", "L3")}
    ax.hlines(y, v["L0"], v["L3"], color=LIGHT, lw=2.2)
    ax.scatter(v["L0"], y, facecolor="white", edgecolor=ORANGE, s=20, lw=1.3, zorder=3, label="American model, unchanged (L0)")
    ax.scatter(v["L3"], y, color=BLUE, s=20, zorder=4, label="adapted (L3)")
    for yy, a in zip(y, v["L3"]):
        ax.text(101.2, yy, f"{a:.1f}", va="center", fontsize=8)
    ax.axvline(90, color=INK, lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in order])
    ax.set_xlim(68, 101)
    ax.set_xlabel("balanced accuracy on unseen seeds (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.45, 1.0), ncol=2, columnspacing=1, handletextpad=0.2)
    save(fig, "three countries")


def cutoffs():
    """where the best cut off lies in three places, and how many labelled local drivers find it (scripts/local_cutoffs.py)"""
    d, n, rows = read("local_cutoffs_curve"), read("local_cutoffs_drivers"), read("local_cutoffs")
    us = rows[rows["rule"] == "American cut off"]["cut"].iloc[0]
    kept = rows[rows["rule"] == "best balanced accuracy"].set_index("road")["cut"]
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.3), gridspec_kw={"hspace": 0.4, "height_ratios": [1.15, 1]})
    for place, lab, c, ls, cut in (("UAH", "real drivers (UAH)", GREEN, "-.", kept["real UAH drivers"]),
                                   ("Indian", "simulated, India", ORANGE, "--", kept["india_medium"]), ("American", "simulated, America", BLUE, "-", us)):
        q = d[d["place"] == place]
        at = lambda x: 100 * np.interp(x, q["cut"], q["balanced_accuracy"])      # noqa: B023, E731
        ax[0].plot(q["cut"], 100 * q["balanced_accuracy"], color=c, ls=ls, label=lab)
        ax[0].plot(cut, at(cut), "D", color=c, ms=5.5, zorder=6)
        if place != "American":
            ax[0].plot(us, at(us), "o", mfc="white", mec=c, ms=5, mew=1.3, zorder=5)
    ax[0].axvline(us, color=INK, lw=0.8, ls=":", zorder=0)
    ax[0].text(us + 0.12, 45.6, "American cut off", fontsize=7.6, va="bottom")
    tick = [0.003, 0.01, 0.03, 0.08, 0.33, 0.7, 0.95]
    ax[0].set(xlim=(-6, 3.4), ylim=(45, 101), xticks=[np.log(a / (1 - a)) for a in tick], xlabel="cut off on $p$", ylabel="balanced accuracy (%)")
    ax[0].set_xticklabels([str(a) for a in tick])
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.46, 0.99), ncol=3, columnspacing=0.9, handlelength=1.7, handletextpad=0.4, fontsize=7.4)
    n = n[n["rule"] == "best balanced accuracy"]
    for road, lab, c, m, k, dy in (("autobahn_medium", "Autobahn", BLUE, "o", 0.94, 0.9), ("india_medium", "Arterial (India)", ORANGE, "s", 1, -0.9),
                                   ("indiajn_medium", "Junction (India)", GREEN, "^", 1.06, 0)):
        q = n[n["road"] == road]
        ax[1].errorbar(q["drivers"] * k, 100 * q["mean"], yerr=[100 * (q["mean"] - q["low"]), 100 * (q["high"] - q["mean"])], color=c, marker=m, ms=3.8,
                       lw=1.3, elinewidth=0.9)
        ax[1].text(240, 100 * q["mean"].iloc[-1] + dy, lab, fontsize=7.8, va="center")
    ax[1].set_xscale("log")
    ax[1].set_xticks([10, 20, 50, 100, 200])
    ax[1].set_xticklabels(["10", "20", "50", "100", "200"])
    ax[1].minorticks_off()
    ax[1].set(xlim=(8.5, 560), ylim=(68, 100), xlabel="labelled local drivers that place the cut off", ylabel="balanced accuracy (%)")
    save(fig, "cut offs")


def explain():
    from datasets.windows import per_second_terms
    u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    pick = [t for t in sorted(u["vid"].unique()) if "D2" in t and "MOTORWAY" in t]

    def parts(trip):
        p = u[u["vid"] == trip].sort_values("t")
        T = np.c_[(p["speed_kmh"] / 150).clip(upper=1) ** 2, (p["accel"].abs() / 5).clip(upper=1), p["t_prox2"], p["t_wave"]]
        return (p["t"] - p["t"].iloc[0]).to_numpy() / 60, pd.DataFrame(np.nan_to_num(T) * W * 100).rolling(60, min_periods=10).mean().to_numpy()
    fig, ax = plt.subplots(figsize=(7.1, 1.9))
    t, T = parts(next(x for x in pick if "AGGRESSIVE" in x))
    ax.stackplot(t, T.T, colors=[BLUE, ORANGE, GREEN, GOLD], alpha=0.9, labels=["speed", "acceleration", "closeness", "lane offset"], lw=0)
    t, T = parts(next(x for x in pick if "NORMAL" in x))
    ax.plot(t, T.sum(1), color=INK, lw=1.2, ls=(0, (4, 2.5)), label="same driver, normal trip (total)")
    ax.set(xlabel="minutes into the trip", ylabel="index, 60 s average", xlim=(0, 16), ylim=(0, 58))
    ax.legend(ncol=5, loc="upper left", handlelength=1.4, columnspacing=1.1)
    save(fig, "explained flag")


def chain():
    """how AI_opt and the agent work together (final report)"""
    fig, ax = plt.subplots(figsize=(7.4, 1.95))
    X = [(0.0, 0.17, "Watch", "speed, acceleration,\ngap, lane, second\nby second", 0), (0.215, 0.17, "Inputs", "four terms, four\ncues, jerk and side-\nways acceleration", 0),
         (0.43, 0.17, "$\\mathbf{AI}_{\\mathbf{opt}}(n)$", "probability $p_n$ that\nthe driver is\naggressive", 1), (0.645, 0.17, "PPO agent", "is $p_n$ certain\nenough, or is one\nmore look worth it?", 1),
         (0.86, 0.14, "Label", "normal or\naggressive", 0)]
    for i, (x, w, t, s, hi) in enumerate(X):
        ax.add_patch(FancyBboxPatch((x, 0.36), w, 0.6, boxstyle="round,pad=0,rounding_size=0.012", fc=RED if hi else "#F6F2F2", ec=RED, lw=0.8, mutation_aspect=3.8))
        c = "white" if hi else INK
        ax.text(x + w / 2, 0.86, t, ha="center", va="center", weight="bold", color=c, fontsize=9.5)
        ax.text(x + w / 2, 0.58, s, ha="center", va="center", color=c, fontsize=7.9, linespacing=1.25)
        if i:
            ax.annotate("", (x, 0.66), (X[i - 1][0] + X[i - 1][1], 0.66), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.plot([0.73, 0.73, 0.085], [0.36, 0.14, 0.14], color=INK, lw=0.9)
    ax.annotate("", (0.085, 0.36), (0.085, 0.13), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text(0.41, 0.16, "not yet: watch 1, 5 or 15 more seconds", ha="center", va="bottom", fontsize=8.8)
    ax.text(0.838, 0.70, "yes", ha="center", va="bottom", fontsize=8.8)
    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(0.05, 1)
    ax.axis("off")
    fig.savefig(os.path.join(REPO_ROOT, "scripts", "vipp301_docs", "tex", "fig", "agent_chain.png"), dpi=230, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def stopping(H=60, seed=0):
    """AI_opt(n) of three unseen drivers second by second, and the moment at which the agent gives its label"""
    import ppo_ai_opt as pa
    trips = pa.pb.load(extra=True)
    e = pa.final_rule(read("ppo_ai_opt_episodes"))
    e = e[e["seed"] == seed].reset_index(drop=True)
    e["right"] = e["y"] == e["label"]
    q = e[e["right"]]
    pick, used = [], []                                            # the first correct case of each kind, three different drivers
    for y, lo, hi in ((True, 4, 20), (False, 8, 30), (True, 40, 60)):
        pick.append(q[(q["y"] == y) & q["seconds"].between(lo, hi) & ~q["driver"].isin(used)].iloc[0])
        used.append(pick[-1]["driver"])
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for r, c, ls, lab in zip(pick, (ORANGE, BLUE, GREEN), ("-", "-", "--"), ("aggressive, clear", "normal, clear", "aggressive, doubtful")):
        m, s = pa.AIOpt([t for t in trips if t["driver"] != r["driver"]]), next(t for t in trips if t["trip"] == r["trip"])
        n = np.arange(1, min(H, s["T"] - r["start"]) + 1)
        p = 1 / (1 + np.exp(-np.array([m(pa.seen(s, r["start"], k), k) for k in n])))
        k = int(r["seconds"])
        ax.plot(n[:k], p[:k], color=c, ls=ls, label=lab)
        ax.plot(n[k - 1:], p[k - 1:], color=c, ls=ls, alpha=0.25)
        ax.plot(k, p[k - 1], "D", color=c, ms=5)
        print(r["trip"], "start", r["start"], "label after", k, "s, p", round(p[k - 1], 3))
    ax.axhline(0.5, color=LIGHT, lw=0.8, zorder=0)
    ax.set(xlabel="seconds watched $n$", ylabel=r"$p_n=\mathrm{AI_{opt}}(n)$", xlim=(0, H), ylim=(0, 1.02))
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, columnspacing=1, handlelength=1.6, fontsize=7.4)
    save(fig, "stopping")


ALL = [chain, stopping, overview, terms, surface, weights, roc, ablation, decision, shift, countries, cutoffs, explain]
if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for f in ALL:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
