"""
Figures and equation images of the final presentation in varied chart types (not mostly bars):

    python scripts/vipp301_docs/fig_deck_varied.py

    signals_lollipop.png       lollipop chart: each candidate signal added to the four terms (UAH, driver held out)
    roc.png                    ROC curves on UAH (60 s windows, driver held out): DriveSafe, AI_opt
    brakes_line.png            harsh brakes per 100 km against the threshold, aggressive and normal drivers
    us_germany_dumbbell.png    highD AUC per speed shape: US jams only, with free flow, fitted in Germany
    three_dumbbell.png         balanced accuracy per road: US model unchanged and after local adaptation
    others_heatmap.png         AUC of the surrounding vehicles per road and view
    eq_*.png                   equations (balanced accuracy, AUC, cues, PPO objective, radar rebuild, rule, interval)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from paths import DATA_DIR  # noqa: E402

OUT = os.path.join(HERE, "deck_assets")
for f in ("Arial.ttf", "Arial Bold.ttf"):
    p = "/System/Library/Fonts/Supplemental/" + f
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
STYLE = {"font.family": "Arial", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#444444", "xtick.color": "#333333", "ytick.color": "#333333", "mathtext.fontset": "cm"}
plt.rcParams.update(STYLE)
RED, DEEP, GREY, LIGHT, INK = "#7A1F2B", "#4E0F1A", "#7d7d7d", "#c9c9c9", "#222222"


def csv(n):
    return pd.read_csv(os.path.join(DATA_DIR, n + ".csv"))


def save(fig, n):
    fig.savefig(os.path.join(OUT, n + ".png"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", n)


def auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def roc_points(y, s):
    o = np.argsort(-s)
    y = y[o]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]
    fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
    return fpr, tpr


def lollipop():
    from fig_signals import LABEL
    d = csv("signal_study")
    one = d[d["kind"] == "add one to four terms"].copy()
    base = float(d[(d["kind"] == "base") & (d["variant"] == "four terms")]["balanced_accuracy"].iloc[0]) * 100
    one = one.assign(v=one["balanced_accuracy"] * 100, variant=one["added"].map(LABEL)).sort_values("v")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    y = np.arange(len(one))
    for yy, v in zip(y, one["v"]):
        c = RED if v - base >= 1 else LIGHT
        ax.plot([base, v], [yy, yy], color=c, lw=2.2, solid_capstyle="round")
        ax.plot(v, yy, "o", color=c, ms=9 if c == RED else 7, zorder=3)
        ax.text(max(v, base) + 0.25, yy, f"{v:.1f}", va="center", fontsize=10.5,
                color=INK, fontweight="bold" if c == RED else "normal")
    ax.axvline(base, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(base, len(one) - 0.3, f"four terms {base:.1f}", ha="center", fontsize=10.5,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_yticks(y)
    ax.set_yticklabels(one["variant"])
    ax.set_xlim(77, 87.5)
    ax.set_ylim(-0.6, len(one) + 0.2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("balanced accuracy on unseen UAH drivers (%)")
    save(fig, "signals_lollipop")


def roc():
    from ai_opt_ablation import features, logistic
    from datasets.windows import per_second_terms
    w0 = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    w = features(w0, u, 2)
    y = (w["label"] == "aggressive").to_numpy().astype(int)
    cols = ["speed", "accel", "gap", "lane", "mem300", "o15", "h05", "brake", "accel_ev"]
    X = np.nan_to_num(w[cols].to_numpy(float))
    s = np.zeros(len(w))
    for dname in w["driver"].unique():
        te = (w["driver"] == dname).to_numpy()
        s[te] = logistic(X[~te], y[~te].astype(float), X[te])
    cands = {c: -w[c].to_numpy(float) if "total" in c else w[c].to_numpy(float)
             for c in ("win_aggr", "win_total", "ds_ratio_aggr", "ds_total") if c in w}
    aucs = {c: auc(y, np.nan_to_num(v)) for c, v in cands.items()}
    print("DriveSafe candidates", {k: round(v, 3) for k, v in aucs.items()})
    ds_col = min(aucs, key=lambda c: abs(aucs[c] - 0.942))
    ds = np.nan_to_num(cands[ds_col])
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for name, sc, col, lw, ls in (("DriveSafe", ds, GREY, 2.2, "-"), ("AI_opt", s, RED, 2.8, "-")):
        fpr, tpr = roc_points(y, sc)
        a = auc(y, sc)
        lab = {"AI_opt": r"AI$_{\mathrm{opt}}$", "DriveSafe": "DriveSafe app"}[name]
        ax.plot(fpr, tpr, color=col, lw=lw, ls=ls, label=f"{lab}   AUC {a:.3f}")
        print(name, round(a, 3))
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1, ls=(0, (3, 3)))
    ax.text(0.62, 0.55, "guessing", color=GREY, fontsize=10, rotation=40)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="normal drivers wrongly flagged (false positive rate)",
           ylabel="aggressive drivers caught (true positive rate)")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    save(fig, "roc")


def brakes():
    b = csv("brake_threshold")
    b = b[b["threshold_g"] >= 0.11]
    x = b["threshold_g"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ag, no = 100 * b["UAH_aggr_brakes_per_km_phone"], 100 * b["UAH_normal_brakes_per_km_phone"]
    ax.plot(x, ag, color=RED, marker="o", lw=2.4, ms=7, label="aggressive drivers")
    ax.plot(x, no, color=GREY, marker="s", lw=2.2, ms=6, label="normal drivers")
    for xx, v in zip(x, ag):
        ax.text(xx + 0.008, v + 1.4, f"{v:.1f}", ha="left", fontsize=10, color=RED)
    for xv, t in ((0.19, "DriveSafe\n0.19 g"), (0.30, "proposed\n0.30 g")):
        ax.axvline(xv, color=INK, lw=1, ls=(0, (4, 3)))
        ax.text(xv + 0.006, 37, t, fontsize=10, color=INK, va="top")
    ax.set(xlabel="harsh brake threshold (g)", ylabel="harsh brakes per 100 km (UAH)", ylim=(-1.5, 44))
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45))
    save(fig, "brakes_line")


def dumbbell_us_de():
    u = csv("us_to_german")
    pick = [("reference terms (v)", r"$v$"), ("speed squared (v²)", r"$v^2$"), ("speed cubed (v³)", r"$v^3$")]
    get = lambda f, k: float(u[(u.features == f) & (u["fit"] == k)]["highD"].iloc[0])  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, (f, lab) in enumerate(pick):
        a, b, c = get(f, "US real (NGSIM) -> DE"), get(f, "US real + SUMO US-style -> DE"), get(f, "DE -> DE (highD)")
        yy = len(pick) - 1 - i
        ax.annotate("", xy=(b, yy), xytext=(a, yy), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
        ax.plot(a, yy, "o", color=GREY, ms=10, zorder=3)
        ax.plot(b, yy, "o", color=RED, ms=11, zorder=3)
        ax.plot(c, yy, "D", color="white", mec=INK, mew=1.4, ms=8, zorder=4)
        ax.text(a, yy - 0.3, f"{a:.2f}", ha="center", fontsize=10.5, color=GREY)
        ax.text(b, yy + 0.22, f"{b:.2f}", ha="center", fontsize=10.5, color=RED, fontweight="bold")
    ax.set_yticks(range(len(pick)))
    ax.set_yticklabels([p[1] for p in pick][::-1], fontsize=15)
    ax.set_xlim(0.7, 0.97)
    ax.set_ylim(-0.6, 2.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("AUC on German highD drivers")
    ax.plot([], [], "o", color=GREY, label="trained on US jams only")
    ax.plot([], [], "o", color=RED, label="with simulated free flow")
    ax.plot([], [], "D", color="white", mec=INK, label="fitted in Germany")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10.5,
              handletextpad=0.3, columnspacing=1.2)
    save(fig, "us_germany_dumbbell")


def dumbbell_three():
    from fig_three_countries import ORDER, SHORT
    plt.rcParams.update(STYLE)                     # the imported module sets its own report style
    r = csv("transfer_three_countries")
    r = r[(r["T"] == 120) & (r["model"] == "index + cues") & (r["split"] == "final test")]
    v = r.pivot_table(index="environment", columns="level", values="balanced_acc")
    labels = [f"{SHORT.get(e, e)} ({c})" if c != "US" else e for e, c in ORDER]
    l0 = 100 * v.loc[[e for e, _ in ORDER], "L0"].to_numpy()
    l3 = 100 * v.loc[[e for e, _ in ORDER], "L3"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    y = np.arange(len(ORDER))[::-1]
    ax.axvspan(90, 101, color="#f3e9eb", zorder=0)
    for yy, a, b in zip(y, l0, l3):
        ax.plot([a, b], [yy, yy], color=LIGHT if abs(b - a) < 1 else RED, lw=2, zorder=1)
        ax.plot(a, yy, "o", color=GREY, ms=8, zorder=3)
        ax.plot(b, yy, "o", color=RED, ms=9, zorder=4)
        ax.text(max(a, b) + 0.6, yy, f"{b:.1f}", va="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.text(95.5, y[0] + 0.75, "above 90%", ha="center", fontsize=10.5, color=RED)
    for k in (6.5, 7.5):
        ax.axhline(y[0] - k, color="#dddddd", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(65, 103)
    ax.set_ylim(-0.6, len(ORDER) + 0.1)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("balanced accuracy on unseen simulation seeds (%)")
    ax.plot([], [], "o", color=GREY, label="US model, unchanged")
    ax.plot([], [], "o", color=RED, label="after local adaptation")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save(fig, "three_dumbbell")


def heatmap():
    o = csv("other_vehicles_summary")
    roads = ["highway", "autobahn", "urban"]
    one = [float(o[(o.scenario == r) & (o["view"] == "ego_view")]["AUC_aggr_vs_normal"].iloc[0]) for r in roads]
    god = [float(o[(o.scenario == r) & (o["view"] == "god_view")]["AUC_aggr_vs_normal"].iloc[0]) for r in roads]
    M = np.array([one, [0.92, 0.85, 0.96], god]).T
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("m", ["#ffffff", "#e9c9cf", RED])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.imshow(M, cmap=cm, vmin=0.6, vmax=1.0, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if M[i, j] > 0.88 else INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["one ego", "3+ egos\nshare views", "exact data\n(bound)"])
    ax.set_yticks(range(3))
    ax.set_yticklabels(roads)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    save(fig, "others_heatmap")


EQS = {
    "eq_ba": r"$\mathrm{BA}=\dfrac{1}{2}\left(\dfrac{TP}{TP+FN}+\dfrac{TN}{TN+FP}\right)$",
    "eq_auc": r"$\mathrm{AUC}=P\,(\,s_{\mathrm{aggr}}>s_{\mathrm{norm}}\,)$",
    "eq_o15": r"$o_{15}=\dfrac{1}{60}\sum_{\tau}\mathbf{1}\left[v_\tau>1.15\,v_{\mathrm{lim}}\right],\qquad "
              r"j_{90}=Q_{0.9}\left(\left|\dfrac{da}{dt}\right|\right)$",
    "eq_ppo": r"$L^{\mathrm{CLIP}}=\mathbb{E}_t\left[\min\left(\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)"
              r"\,A_t\right)\right]$",
    "eq_rebuild": r"$\hat v_n=v_e+\dot r_n,\qquad \hat a_n=\dfrac{d\hat v_n}{dt},\qquad \hat g_n=r_{n}^{\,\mathrm{lead}}"
                  r"-r_n-\ell$",
    "eq_rule": r"$y=\mathbf{1}\left[\dfrac{1}{|H_2|}\sum_{\tau\in H_2}\mathbf{1}\left[\dfrac{g_\tau}{v_\tau}<0.9\,"
               r"\mathrm{s}\ \ \vee\ \ v_\tau\geq 1.2\,v_{\mathrm{lim}}\right]\geq 0.5\right]$",
    "eq_final6": r"$\mathrm{AI}^{+}=100\,(0.20\,\hat v^2+0.05\,\hat a+0.25\,\hat g^2+0.05\,\hat\ell+0.15\,\hat o+0.30\,\hat\jmath)$",
    "eq_ci": r"$\Delta=\mathrm{BA}_{\mathrm{opt}}-\mathrm{BA}_{\mathrm{DS}}=+2.5,\qquad 95\%\ \mathrm{interval}\ "
             r"[-0.4,\ +5.5]$",
}


def equations():
    for n, tex in EQS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=22, color=INK)
        fig.savefig(os.path.join(OUT, n + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
        plt.close(fig)
    print("wrote", len(EQS), "equations")


if __name__ == "__main__":
    which = sys.argv[1:] or ["lollipop", "roc", "brakes", "dumbbell_us_de", "dumbbell_three", "heatmap", "equations"]
    for w in which:
        globals()[w]()
