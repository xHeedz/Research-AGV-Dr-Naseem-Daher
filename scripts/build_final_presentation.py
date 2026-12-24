"""
Final presentation VIPP 301A (9 to 10 Dec 2026), 20 minutes. Same style as scripts/build_weekly_nov15_v2.py.

    python scripts/build_final_presentation.py "<output file>.pptx"
Reads: data/shape_combos.csv, kan_curves.csv, ai_opt_ablation.csv, ai_opt_noise.csv, ai_opt_generalize.csv,
other_vehicles_summary.csv, other_vehicles_fused.csv, ppo_after*.csv, brake_threshold.csv, clean/uah.csv.gz
"""
import os
import sys

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_weekly_nov15_v2 as S  # noqa: E402
from build_weekly_nov15_v2 import (DARK, GREY, INK, MAROON, SH, SW, WHITE, arrow, box, bullets, chart, eq,  # noqa: E402
                                   frame, heading, key, text)

DATA = S.DATA_DIR
OUT_DIR = os.path.abspath(os.path.join(DATA, "..", "..", "Final Presentation"))
OUT = os.path.join(OUT_DIR, "Final Presentation VIPP 301A.pptx")
M, LG = "#" + MAROON, "#B9B9B9"
S.TOTAL = 16


def csv(name):
    p = os.path.join(DATA, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def picture(s, fn, name, x, y, w, size):
    s.shapes.add_picture(chart(os.path.join(S.TMP, name), fn, size), Inches(x), Inches(y), width=Inches(w))


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


# 1 ─────────────────────────────────────────────────────────────────────────
def title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    b = box(s, 0.25, 2.1, SW - 0.5, 1.5, fill=MAROON, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    b.adjustments[0] = 0.12
    text(s, 0.25, 2.1, SW - 0.5, 1.5, [[("A Reliable, Explainable Driver Aggressiveness Index", {})],
                                       [("from simulation to real drivers in the US and Germany", {"size": 18})]],
         size=32, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0, 4.2, SW, 0.5, "Hadi Al Shmaissani      Supervisor: Dr. Naseem Daher", size=20, align=PP_ALIGN.CENTER)
    text(s, 0, 4.85, SW, 0.8, [[("VIPP 301A Final Presentation  ·  Department of Electrical and Computer Engineering", {})],
                               [("American University of Beirut  ·  December 2026", {})]], size=15, align=PP_ALIGN.CENTER)
    box(s, 0, SH - 0.36, SW, 0.36, fill=DARK)
    box(s, SW - 2.6, SH - 0.36, 2.6, 0.36, fill=MAROON)
    text(s, SW - 2.6, SH - 0.31, 2.3, 0.3, f"1 / {S.TOTAL}", size=11, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    notes(s, "Two semesters on one question: can a car tell, from driving signals alone, whether a driver is aggressive, "
             "in a way that is accurate, explainable and carries to other countries.")


# 2 ─────────────────────────────────────────────────────────────────────────
def journey(prs):
    s = frame(prs, "Two Semesters in One Line", "VIPP 201A (simulation) → VIPP 301A (real drivers)", "Overview", 2)
    steps = [("Spring: simulation", ["index + RL agents", "SUMO, shockwaves", "91 / 82 / 88% agreement", "(after a 100% leak)"]),
             ("Fall: real data", ["UAH drivers", "NGSIM (US), highD (DE)", "bugs and density found", "data cleaned"]),
             ("Index", ["shapes learned by a KAN", "AI_opt with DriveSafe", "cues and memory"]),
             ("Agent", ["PPO: watch or label", "physics risk reward", "reward hacking fixed"]),
             ("Final", ["other vehicles", "ablation, sensitivity", "generalization"])]
    w, gap, y = 2.2, 0.38, 1.75
    x0 = (SW - (5 * w + 4 * gap)) / 2
    for i, (h, lines) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(s, x, y, w, 0.85, fill=MAROON if i == 4 else None, line=INK)
        text(s, x, y, w, 0.85, h, size=17, color=WHITE if i == 4 else INK, bold=i == 4, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, x, y + 1.05, w, 1.8, [[(t, {})] for t in lines], size=14, color=GREY, align=PP_ALIGN.CENTER)
        if i < 4:
            arrow(s, x + w, y + 0.42, x + w + gap, y + 0.42)
    heading(s, 0.45, 4.45, "Data used", w=12)
    bullets(s, 0.6, 4.95, 12.3, [[("Labelled: ", {"bold": True}), ("UAH-DriveSet (6 real drivers), SUMO drivers with planted types", {})],
                                 [("Unlabelled: ", {"bold": True}), ("NGSIM (US), pNEUMA (Athens), highD, exiD, inD, rounD, uniD (Germany)", {})]],
            size=15, gap=0.5)
    key(s, 6.25, "Lesson:", "every \"too good\" number had a hidden cause: shared values (100%), noise and jams (99%), memory (second 1).")
    notes(s, "Spring was simulation only: the index, RL agents, shockwaves. The 100 percent agreement turned out to be a "
             "leak and the honest numbers were 91, 82 and 88 percent. This semester moved to real drivers: bugs and traffic "
             "density were found, the data was cleaned, the formula's shapes were learned with a KAN, and the agent was "
             "rebuilt. Today: the final index, the agent, other vehicles, and how well it all holds up.")


# 3 ─────────────────────────────────────────────────────────────────────────
def shapes(prs):
    s = frame(prs, "1. The Index: Shapes Learned, Then Chosen", "KAN curves → 72 combinations tested together", "Index", 3)
    k = csv("kan_curves.csv")

    def curves(ax):
        for data, col, lab in (("uah", M, "real UAH drivers"), ("planted", "#777777", "SUMO drivers")):
            c = k[(k["data"] == data) & (k["input"] == "speed") & (k["x"] >= 0) & (k["x"] <= 1)]
            y = c["phi"] - c["phi"].iloc[0]
            ax.plot(c["x"] * 150, y / y.max(), color=col, lw=2.6, label=lab)
        x = np.linspace(0, 1, 50)
        ax.plot(x * 150, x ** 2, ":", color=INK and "#111111", lw=1.6, label="v² (chosen)")
        ax.set_xlabel("speed (km/h)", fontsize=12)
        ax.set_ylabel("learned speed curve (scaled)", fontsize=12)
        ax.legend(frameon=False, fontsize=11)
    picture(s, curves, "kan.png", 0.4, 1.4, 6.2, (6.2, 4.1))
    c = csv("shape_combos.csv")
    best = {p: c[c["speed"] == p]["mean_of_tests"].max() for p in ("v^1", "v^2", "v^3", "v^4")}
    heading(s, 7.0, 1.45, "What the KAN does", w=6)
    text(s, 7.0, 1.9, 5.9, 1.0, "learns one curve per signal instead of one weight; each curve is matched to a simple "
         "shape (x, x², x³, √x)", size=15, color=GREY)
    heading(s, 7.0, 2.95, "72 combinations, all shapes changed together", w=6, size=17)
    text(s, 7.0, 3.4, 5.9, 1.0, f"best per speed shape:  v {best['v^1']:.3f}  ·  v² {best['v^2']:.3f}  ·  "
         f"v³ {best['v^3']:.3f}  ·  v⁴ {best['v^4']:.3f}\nall top 8 use v² and g²", size=15)
    eq(s, r"\mathrm{AI} = 100\,(0.35\,\hat v^{2} + 0.15\,\hat a + 0.40\,\hat g^{2} + 0.10\,\hat\ell)", 0, 4.6, size=21,
       left=7.0, boxed=True)
    key(s, 6.45, "Key insight:", "UAH alone wants v³, SUMO wants v²; v² is best on all four tests together and transfers best.")
    notes(s, "The KAN learns a curve for each signal. On real UAH drivers the speed curve bends like v cubed, on SUMO like v "
             "squared. To settle it, every combination of shapes for the four terms was tried together, 72 formulas, "
             "weights refit each time, tested on UAH, two SUMO tests and German highD. v squared and gap squared win; "
             "acceleration and lane shapes barely matter. v squared also has a physical meaning: kinetic energy and "
             "braking distance.")


# 4 ─────────────────────────────────────────────────────────────────────────
def ai_opt(prs):
    s = frame(prs, "2. AI_opt: The Optimized Index", "Index terms with memory + DriveSafe's cues, weights learned", "Index", 4)
    eq(s, r"\mathrm{AI}_{\mathrm{opt}}(t) = \sigma(z),\quad z=\beta_0 + \sum_{i=1}^{4}\beta_i\,\bar x_i(t) + \beta_5\,\tilde S(t)"
          r" + \sum_{j=1}^{4}\gamma_j\,c_j(t)", SW / 2, 1.45, size=24)
    rows = [(r"\bar x_i(t)=\frac{1}{60}\sum_{t-60<\tau\leq t} x_i(\tau)",
             "index terms over the last minute: x₁ = v̂², x₂ = â, x₃ = ĝ², x₄ = ℓ̂"),
            (r"\tilde S(t)=S(\tilde x),\ \ \tilde x=\frac{\sum_{\tau\leq t} e^{-(t-\tau)/300}\,x(\tau)}{\sum_{\tau\leq t} e^{-(t-\tau)/300}}",
             "memory: index score of a 5 min weighted average"),
            (r"c_1,\dots,c_4",
             "DriveSafe cues: share over 15% of the limit, share under 0.5 s headway, harsh brakes, harsh accelerations"),
            (r"\sigma(z)=\frac{1}{1+e^{-z}}", "β, γ learned by logistic regression, one driver held out at a time")]
    for i, (tex, lab) in enumerate(rows):
        y = 2.55 + i * 0.95
        eq(s, tex, 0, y, size=17, left=0.6)
        text(s, 6.3, y + 0.12, 6.7, 0.8, lab, size=15, color=GREY)
    key(s, 6.45, "Reading:", "AI_opt is the probability that the driver is aggressive; every input has a meaning and a weight.")
    notes(s, "AI_opt is the index in its final form. Inside: the four index terms over the last minute, a memory term, the "
             "index score of a five minute weighted average so it remembers how the person has been driving, and "
             "DriveSafe's four cues. A logistic regression learns how much each counts. The output is a probability of "
             "aggressive, from 0 to 1. This replaces the name happy medium.")


# 5 ─────────────────────────────────────────────────────────────────────────
def vs_sota(prs):
    s = frame(prs, "3. Against the State of the Art", "UAH, 60 s windows, every driver held out", "Results", 5)
    names = ["Index (formula)", "DriveSafe app", "AI_opt"]
    aucs, accs = [0.902, 0.942, 0.962], [81.5, 89.2, 91.7]

    def bars(ax):
        x = np.arange(3)
        ax.bar(x - 0.2, aucs, 0.4, color=[LG, "#777777", M], label="AUC")
        ax.bar(x + 0.2, np.array(accs) / 100, 0.4, color=[LG, "#777777", M], alpha=0.55, hatch="//", label="balanced accuracy")
        for i in range(3):
            ax.text(i - 0.2, aucs[i] + 0.006, f"{aucs[i]:.3f}", ha="center", fontsize=12, fontweight="bold")
            ax.text(i + 0.2, accs[i] / 100 + 0.006, f"{accs[i]:.1f}%", ha="center", fontsize=12)
        ax.set_xticks(x, names, fontsize=13)
        ax.set_ylim(0.7, 1.0)
        ax.legend(frameon=False, fontsize=11, loc="upper left")
    picture(s, bars, "sota.png", 0.4, 1.4, 7.4, (7.4, 4.3))
    heading(s, 8.2, 1.6, "What is compared", w=4.8)
    bullets(s, 8.2, 2.1, 4.8, [[("DriveSafe: ", {"bold": True}), ("the app that recorded and scored the UAH trips (fit to its recorded scores: R² 0.96 to 0.998)", {})],
                               [("Same windows, ", {"bold": True}), ("same held-out drivers", {})],
                               [("Threshold ", {"bold": True}), ("picked on training drivers only", {})],
                               [("Whole trip so far: ", {"bold": True}), ("DriveSafe reaches 95.7% with its longer memory", {})]], size=15, gap=0.85)
    key(s, 6.45, "Result:", "AI_opt 91.7% against DriveSafe 89.2%: +2.5 points, 95% interval −0.4 to +5.5 (28 trips).")
    notes(s, "DriveSafe is the established method here: it is the app that recorded and scored the UAH trips. The labels are the "
             "instructions given to the drivers: drive normally, or drive aggressively. On the same one minute "
             "windows, with each driver held out and the threshold chosen without that driver, AI_opt reaches 91.7 percent "
             "balanced accuracy against DriveSafe's 89.2. The plain formula alone is 81.5 percent. When the 28 trips are drawn "
             "again at random, AI_opt is ahead in 95.4 percent of the samples, and the interval of the difference goes from "
             "minus 0.4 to plus 5.5 points. The two are therefore on one level. The DriveSafe score for the whole trip so far "
             "is higher, 95.7 percent, since it remembers the complete trip.")


# 6 ─────────────────────────────────────────────────────────────────────────
def ablation(prs):
    s = frame(prs, "4. Ablation: Remove One Part at a Time", "AI_opt refit without each input", "Robustness", 6)
    a = csv("ai_opt_ablation.csv")
    full = a[a["kind"] == "full"]["balanced_accuracy"].iloc[0]
    d = a[a["kind"].isin(["drop one", "drop group"])].copy()
    d["drop"] = 100 * (full - d["balanced_accuracy"])
    d = d.sort_values("drop")

    def bars(ax):
        lab = [v.replace("without ", "– ") for v in d["variant"]]
        col = [M if x > 1.5 else ("#777777" if x > 0.3 else LG) for x in d["drop"]]
        ax.barh(lab, d["drop"], color=col, height=0.62)
        for i, v in enumerate(d["drop"]):
            ax.text(max(v, 0) + 0.15, i, f"{v:+.1f}", va="center", fontsize=10)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_xlabel("accuracy lost (points)", fontsize=12)
        ax.tick_params(axis="y", labelsize=10.5)
    picture(s, bars, "ablation.png", 0.3, 1.3, 7.6, (7.6, 5.0))
    heading(s, 8.2, 1.5, "What matters", w=4.8)
    bullets(s, 8.2, 2.0, 4.8, [[("Index and cues together: ", {"bold": True}), ("index alone −9.8, cues alone −8.2 points", {})],
                               [("Speeding share, memory, acceleration ", {"bold": True}), ("are the strongest single parts", {})],
                               [("Harsh brakes add nothing ", {"bold": True}), ("(0.19 g is not harsh: rare at a true harsh level)", {})]],
            size=15, gap=0.95)
    key(s, 6.45, "Key insight:", "the two halves are complementary; single terms overlap because the memory carries them.")
    notes(s, "Each input was removed and the model refit. The index terms alone lose 9.8 points and DriveSafe's cues alone "
             "8.2; removing all cues loses 5.8. The combination is what works. The strongest single parts are time over the speed limit, the five "
             "minute memory and acceleration. Removing speed, gap or lane alone barely matters because the memory already "
             "contains them. Harsh brakes add nothing, which matches the threshold study: at a truly harsh level they are "
             "rare.")


# 7 ─────────────────────────────────────────────────────────────────────────
def sensitivity(prs):
    s = frame(prs, "5. Sensitivity and Robustness", "Change one parameter, add sensor noise", "Robustness", 7)
    a, nz = csv("ai_opt_ablation.csv"), csv("ai_opt_noise.csv")
    mem = a[a["kind"] == "memory"]
    taus = [int(v.split()[3]) for v in mem["variant"]]

    def lines(ax):
        ax.plot(taus, 100 * mem["balanced_accuracy"], "o-", color=M, lw=2.6, ms=8)
        for x, y in zip(taus, 100 * mem["balanced_accuracy"]):
            ax.text(x, y + 0.25, f"{y:.1f}", ha="center", fontsize=11)
        ax.set_xscale("log")
        ax.set_xticks(taus, [f"{t // 60 if t >= 60 else t} min" if t >= 60 else f"{t} s" for t in taus])
        ax.set_ylabel("balanced accuracy (%)", fontsize=12)
        ax.set_xlabel("memory time constant", fontsize=12)
        ax.set_ylim(88, 93)
    picture(s, lines, "mem.png", 0.3, 1.35, 6.3, (6.3, 3.9))
    o = nz[nz["model"] == "AI_opt"]
    f = nz[nz["model"] == "formula only"]

    def noise(ax):
        x = np.arange(len(o))
        ax.plot(x, 100 * o["balanced_accuracy"], "o-", color=M, lw=2.6, ms=8, label="AI_opt")
        ax.plot(x, 100 * f["balanced_accuracy"], "s-", color="#777777", lw=2.6, ms=7, label="formula")
        for i, (u, v) in enumerate(zip(100 * o["balanced_accuracy"], 100 * f["balanced_accuracy"])):
            ax.text(i, u + 0.6, f"{u:.1f}", ha="center", fontsize=11)
        ax.set_xticks(x, o["noise"], fontsize=12)
        ax.set_xlabel("sensor noise", fontsize=12)
        ax.set_ylim(70, 96)
        ax.legend(frameon=False, fontsize=11)
    picture(s, noise, "noise.png", 6.8, 1.35, 6.3, (6.3, 3.9))
    text(s, 0.5, 5.4, 12.4, 0.8, "noise levels: speed 1 / 3 / 6 km/h, acceleration 0.2 / 0.5 / 1.0 m/s², gap 5 / 15 / 30%, "
         "lane 0.1 / 0.2 / 0.4 m  ·  speed power: v 90.5%, v² 91.7%, v³ 91.0%", size=13, color=GREY)
    key(s, 6.45, "Key insight:", "memory helps up to about 5 min then flattens; at high noise AI_opt still holds 86%.")
    notes(s, "Left: the memory time constant. Accuracy rises up to about five minutes and then flattens, so five minutes "
             "is enough. Right: sensor noise added to every input before anything is computed. AI_opt goes from 91.7 to "
             "89 percent at medium noise and 86 at high noise; the plain formula is flatter but much lower. The speed "
             "power changes accuracy by about one point.")


# 8 ─────────────────────────────────────────────────────────────────────────
def agent(prs):
    s = frame(prs, "6. The RL Agent: Watch or Label", "PPO decides when it has seen enough of a driver", "Agent", 8)
    steps = ["watch 1 s\n(or 5 s)", "state: index terms,\nmemory, cues", "label:\naggressive / normal"]
    w, gap, y = 3.2, 0.9, 1.45
    x0 = (SW - (3 * w + 2 * gap)) / 2
    for i, t in enumerate(steps):
        x = x0 + i * (w + gap)
        box(s, x, y, w, 0.95, fill=MAROON if i == 2 else None, line=INK)
        text(s, x, y, w, 0.95, [[(l, {})] for l in t.split("\n")], size=16, color=WHITE if i == 2 else INK,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if i < 2:
            arrow(s, x + w, y + 0.47, x + w + gap, y + 0.47)
    heading(s, 0.45, 2.75, "Reward", w=6)
    for i, (lab, tex) in enumerate([("each second watched", r"r=-c_w\,(1+\kappa\,d_t)"),
                                    ("correct / wrong label", r"r=+1\ /\ -1"),
                                    ("missed aggressive", r"r=-(1+\mu\,\max d)")]):
        yy = 3.25 + i * 0.68
        text(s, 0.6, yy + 0.08, 3.0, 0.5, lab, size=15, color=GREY)
        eq(s, tex, 0, yy, size=20, left=3.6)
    eq(s, r"d_t=\max\left[(1-\mathrm{TTC}/4)^2,\,(1-\tau/h_0)^2\right]", 0, 5.4, size=18, left=0.6)
    heading(s, 7.2, 2.75, "Reward hacking, found and fixed", w=6)
    b, a = csv("ppo_after.csv"), csv("ppo_after_watched_mem.csv")
    cb, ca = csv("ppo_after_cars.csv"), csv("ppo_after_watched_mem_cars.csv")
    rows = [("", "before", "after"),
            ("labelled at second 1", f"{100 * (cb['seconds'] <= 1).mean():.0f}%", f"{100 * (ca['seconds'] <= 1).mean():.0f}%"),
            ("median seconds watched", f"{cb['seconds'].median():.0f}", f"{ca['seconds'].median():.0f}"),
            ("UAH balanced accuracy", f"{100 * b['balanced_accuracy'].iloc[0]:.1f}%", f"{100 * a['balanced_accuracy'].iloc[0]:.1f}%")]
    for i, (n, x, y2) in enumerate(rows):
        yy = 3.25 + i * 0.5
        text(s, 7.3, yy, 3.0, 0.45, n, size=15, color=INK if i else MAROON, bold=i == 0)
        text(s, 10.3, yy, 1.2, 0.45, x, size=15, color=GREY if i else MAROON, bold=i == 0, align=PP_ALIGN.CENTER)
        text(s, 11.5, yy, 1.4, 0.45, y2, size=15, color=MAROON, bold=True, align=PP_ALIGN.CENTER)
    text(s, 7.3, 5.35, 5.8, 0.8, "cause: the 5 min memory carried the trip before the agent started watching, and UAH "
         "labels whole trips. fix: memory of the watched seconds only", size=13, color=GREY)
    key(s, 6.45, "Key insight:", "an honest agent decides from what it watched: 84.7 ± 0.8% over three seeds.")
    notes(s, "The agent watches a car second by second and chooses to wait or to label. Waiting costs a little, more when "
             "the situation is dangerous, measured by time to collision and headway. Missing an aggressive driver costs "
             "more when that driver was dangerous. After the last update the agent labelled most cars at second one: its "
             "memory input carried the minutes before it started watching, and UAH labels whole trips, so it already had "
             "the answer. With memory limited to what it watched, the same run reaches 84.5 percent. Over three random seeds the "
             "result is 84.7 plus or minus 0.8 percent, after 17 seconds on average. About 30 percent of the UAH drivers are "
             "still labelled after one second.")


# 9 ─────────────────────────────────────────────────────────────────────────
def kappa(prs):
    s = frame(prs, "7. Revisiting κ and a KAN-Shaped Reward", "How strongly should danger raise the cost of waiting?", "Agent", 9)
    ks, rows = [0, 1, 2, 5, 10], []
    for k in ks:
        tag = "ppo_after_watched_mem" + ("" if k == 5 else f"_k{k}")
        a, c = csv(tag + ".csv"), csv(tag + "_cars.csv")
        if a is not None:
            rows.append((k, 100 * a["balanced_accuracy"].iloc[0], c[c["test"] == "UAH"]["seconds"].mean(),
                         100 * a[a["test"].str.startswith("highD")]["balanced_accuracy"].iloc[0]))
    r = pd.DataFrame(rows, columns=["k", "uah", "sec", "highd"])

    def lines(ax):
        ax.plot(r["k"].astype(str), r["uah"], "o-", color=M, lw=2.6, ms=9, label="UAH balanced accuracy (%)")
        ax.plot(r["k"].astype(str), r["highd"], "s-", color="#777777", lw=2.4, ms=8, label="highD (rule labels, %)")
        for x, y in zip(r["k"].astype(str), r["uah"]):
            ax.text(x, y + 0.5, f"{y:.1f}", ha="center", fontsize=11, color=M)
        ax.set_ylim(76, 90)
        ax.set_ylabel("balanced accuracy (%)", fontsize=12)
        ax2 = ax.twinx()
        ax2.bar(r["k"].astype(str), r["sec"], color=LG, alpha=0.45, width=0.5)
        ax2.set_ylabel("seconds watched on UAH (bars)", fontsize=11)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_xlabel("κ", fontsize=13)
        ax.legend(frameon=False, fontsize=10, loc="upper right")
        ax2.set_ylim(0, 40)
    if len(r):
        picture(s, lines, "kappa.png", 0.3, 1.35, 7.2, (7.2, 4.4))
    kr = csv("ppo_after_kan_reward.csv")
    heading(s, 7.9, 1.5, "KAN curves inside the reward", w=5.2)
    eq(s, r"d_t=\mathrm{clip}\left(\frac{0.35\hat v^2+0.15\hat a+0.40\hat g^2+0.10\hat\ell-0.2}{0.4},0,1\right)", 0, 2.0,
       size=15, left=7.9)
    if kr is not None:
        u, hd = kr.iloc[0], kr[kr["test"].str.startswith("highD")].iloc[0]
        ck = csv("ppo_after_kan_reward_cars.csv")
        bullets(s, 7.9, 3.0, 5.2, [[("UAH: ", {"bold": True}), (f"{100 * u['balanced_accuracy']:.1f}% after {ck[ck['test'] == 'UAH']['seconds'].mean():.0f} s", {})],
                                   [("highD: ", {"bold": True}), (f"{100 * hd['balanced_accuracy']:.1f}%", {})],
                                   [("Danger = ", {"bold": True}), ("the same curves the index uses: one model, explained", {})]],
                size=15, gap=0.62)
    key(s, 6.45, "Choice:", "κ hardly matters. Over three seeds: 84.3 ± 0.8% for κ = 2 and 84.7 ± 0.8% for κ = 5 (kept).")
    notes(s, "Kappa sets how much more a waited second costs when the situation is dangerous. With kappa zero danger does "
             "not matter; large kappa makes the agent decide fast in danger. The sweep shows accuracy and watching time for "
             "each value for one random seed. There kappa equal to 2 looks best. With three seeds the difference disappears. On the right, the danger itself is replaced by the KAN-shaped index of that second, so the reward "
             "uses the same learned curves as the index.")


# 10 ────────────────────────────────────────────────────────────────────────
def others(prs):
    s = frame(prs, "8. Classifying the Other Vehicles", "The ego watches its six neighbours with its own sensors", "Other vehicles", 10)
    sm = csv("other_vehicles_summary.csv")
    slot = sm[(sm["scenario"].str.strip() == "highway") & sm["view"].str.startswith("ego_view, ")]
    auc_of = {v.split(", ")[1]: a for v, a in zip(slot["view"], slot["AUC_aggr_vs_normal"])}
    lanes_y = [1.55, 2.45, 3.35]
    for y in lanes_y + [4.25]:
        box(s, 0.5, y, 6.4, 0.02, fill="BBBBBB")
    pos = {"left front": (4.6, 0), "left rear": (1.2, 0), "front": (4.6, 1), "rear": (1.2, 1),
           "right front": (4.6, 2), "right rear": (1.2, 2)}
    for name, (x, li) in pos.items():
        box(s, x, lanes_y[li] + 0.2, 1.1, 0.5, fill="DDDDDD", line="777777", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, x - 0.3, lanes_y[li] + 0.24, 1.7, 0.45, f"{auc_of.get(name, np.nan):.2f}", size=14, bold=True,
             align=PP_ALIGN.CENTER)
    box(s, 2.9, lanes_y[1] + 0.2, 1.1, 0.5, fill=MAROON, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 2.9, lanes_y[1] + 0.24, 1.1, 0.45, "ego", size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 6.4, 4.45, 6.9, 4.45)
    text(s, 0.5, 4.4, 6.0, 0.4, "AUC per neighbour, SUMO highway (driving direction →)", size=12, color=GREY)
    heading(s, 7.3, 1.45, "Method", w=5.7)
    bullets(s, 7.3, 1.9, 5.7, ["radar-like readings with noise: range, range rate, lateral offset",
                               "rebuild each neighbour's speed, acceleration, wobble, gap (when visible)",
                               "score with the same formula; truth = planted type, never seen"], size=14, gap=0.62)
    fu = csv("other_vehicles_fused.csv")
    tab = [("", "one ego", "3+ egos", "exact data")]
    gv = sm[sm["view"] == "god_view"]
    god = pd.Series(gv["AUC_aggr_vs_normal"].to_numpy(), index=gv["scenario"].str.strip())
    for sc in ("highway", "autobahn", "urban"):
        f = fu[fu["scenario"].str.strip() == sc].set_index("view")["AUC_aggr_vs_normal"]
        tab.append((sc, f"{f['single ego']:.2f}", f"{f['fused, seen by >= 3 egos']:.2f}", f"{god[sc]:.2f}"))
    for i, row in enumerate(tab):
        for j, c in enumerate(row):
            text(s, 7.4 + j * 1.4, 3.95 + i * 0.42, 1.4, 0.4, c, size=14, bold=i == 0 or j == 0,
                 color=MAROON if i == 0 else (INK if j else GREY), align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
    key(s, 5.85, "Closes the original loop:", "in spring the agent and the truth read the same SUMO values (100% leak); "
        "here the ego only uses its own sensors and the truth is the planted type.")
    key(s, 6.6, "Key insight:", "cars behind are easy (their gap to the ego is visible); cars in front need shared views.")
    notes(s, "The ego monitors six cars: ahead and behind in its lane and in each side lane, within 60 metres. It does not "
             "read their telemetry. Like a radar it measures range, range rate and lateral offset with noise, and rebuilds "
             "each neighbour's speed, acceleration, lane wobble and, when both cars are visible, its gap. The same formula "
             "scores them. The true type comes from SUMO and is never seen by the ego. Cars behind score 0.95 because their "
             "gap is the distance to the ego. Cars in front are harder because their gap is hidden. When several cars share "
             "what they see, AUC rises to 0.92 on the highway and 0.96 in the city, close to the exact-data bound. This also "
             "closes the open question from the spring loop, where the agent and the truth read the same values.")


# 11 ────────────────────────────────────────────────────────────────────────
def generalize(prs):
    s = frame(prs, "9. Generalization: Trained on UAH, Tested Elsewhere", "No retraining, threshold from UAH", "Generalization", 11)
    g = csv("ai_opt_generalize.csv")
    tests = list(dict.fromkeys(g["test"]))
    short = {t: t.replace(" (true types)", "\n(true types)").replace(" (real German, future rule break)", "\n(future rule break)")
             for t in tests}

    def bars(ax):
        x = np.arange(len(tests))
        for k, (m, col) in enumerate((("formula only", LG), ("AI_opt", M), ("DriveSafe cues only", "#777777"))):
            v = [g[(g["model"] == m) & (g["test"] == t)]["AUC"].iloc[0] for t in tests]
            ax.bar(x + (k - 1) * 0.26, v, 0.26, color=col, label=m)
            for xi, vi in zip(x, v):
                ax.text(xi + (k - 1) * 0.26, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x, [short[t] for t in tests], fontsize=10)
        ax.set_ylim(0.4, 1.12)
        ax.set_ylabel("AUC", fontsize=12)
        ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper left")
    picture(s, bars, "gen.png", 0.3, 1.3, 8.2, (8.2, 4.6))
    heading(s, 8.8, 1.5, "What carries over", w=4.3)
    bullets(s, 8.8, 2.0, 4.3, [[("The formula ", {"bold": True}), ("transfers best (highD 0.90, SUMO 0.90 to 0.98)", {})],
                               [("AI_opt ", {"bold": True}), ("is best at home but leans on UAH-specific cues", {})],
                               [("DriveSafe cues ", {"bold": True}), ("do not transfer (0.41 to 0.71)", {})],
                               [("Fixed cut offs ", {"bold": True}), ("do not transfer: the threshold reads the road", {})]],
            size=14, gap=0.85)
    key(s, 6.45, "Key insight:", "physics-shaped terms generalize; rule counts tuned to one country do not.")
    notes(s, "Both models were fit once on all UAH drivers and applied unchanged. On SUMO drivers with true types and on "
             "real German highD, where the first half of a track predicts a rule break in the second half, the plain "
             "formula carries over best. AI_opt is the best model at home but part of its strength is DriveSafe's cues, "
             "which are tuned to the UAH trips and do not carry over. The cut off also does not carry over; it needs "
             "to be set per road type.")


# 12 ────────────────────────────────────────────────────────────────────────
def germany(prs):
    s = frame(prs, "10. US → Germany: Why It Broke and How It Was Fixed", "Ground truth without labels", "Generalization", 12)
    heading(s, 0.45, 1.45, "Why it broke", w=6)
    bullets(s, 0.6, 1.95, 6.0, [[("US data (NGSIM) is all jams: ", {"bold": True}), ("German speeds were never seen", {})],
                                [("Gap in metres: ", {"bold": True}), ("dense traffic looked aggressive", {})],
                                [("v³: ", {"bold": True}), ("fast but normal autobahn driving looked aggressive", {})]],
            size=15, gap=0.62)
    heading(s, 0.45, 4.0, "How it was fixed", w=6)
    bullets(s, 0.6, 4.5, 6.0, [[("Free-flow traffic ", {"bold": True}), ("added to training: highD 0.74 → 0.91", {})],
                               [("Speed against limit and traffic, ", {"bold": True}), ("v² instead of v³", {})]],
            size=15, gap=0.62)
    heading(s, 7.0, 1.45, "German ground truth, from independent sources", w=6, size=17)
    for i, (h, t) in enumerate((("People", "2 to 3 raters on about 300 highD cars, Cohen's κ"),
                                ("Effect on others", "cut in with TTC < 1.5 s, car behind brakes hard"),
                                ("Later behaviour", "rule breaks in the second half of the track"),
                                ("Simulation", "SUMO autobahn with planted types"))):
        y = 1.95 + i * 0.95
        box(s, 7.0, y, 1.9, 0.75, fill=MAROON if i == 0 else None, line=INK)
        text(s, 7.0, y, 1.9, 0.75, h, size=14, color=WHITE if i == 0 else INK, bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, 9.1, y + 0.12, 4.0, 0.7, t, size=14, color=GREY)
    key(s, 6.45, "Rule:", "a German car counts as aggressive only where independent sources agree.")
    notes(s, "Moving from US to German data broke the model for three reasons: US data is mostly jams, the gap was in metres "
             "so dense traffic looked aggressive, and a steep speed curve made fast but normal autobahn driving look "
             "aggressive. Adding free-flow traffic and measuring speed against the limit and the traffic fixed most of it. "
             "Germany has no labels, so ground truth must come from sources that do not use the model's own inputs: human "
             "raters with measured agreement, the car's effect on others, its later behaviour, and simulation.")


# 13 ────────────────────────────────────────────────────────────────────────
def side_by_side(prs):
    s = frame(prs, "11. Both Approaches Side by Side", "Index (AI_opt) vs RL agent (PPO)", "Comparison", 13)
    g = csv("ai_opt_generalize.csv")
    hd = g[(g["model"] == "AI_opt") & g["test"].str.startswith("highD")]["AUC"].iloc[0]
    rows = [("", "AI_opt (index)", "PPO agent"),
            ("UAH balanced accuracy", "91.7%", "84.7 ± 0.8% (three seeds)"),
            ("time to a decision", "60 s window + 5 min memory", "about 12 to 17 s, chosen by the agent"),
            ("explainability", "9 named inputs with weights", "reward is physical; policy is a network"),
            ("transfer to Germany", f"AUC {hd:.2f} on highD (formula 0.90)", "84% on highD, 59 to 64% in cities"),
            ("best use", "scoring, reports, insurance", "in the loop: decide fast, react to danger")]
    for i, (n, x, y) in enumerate(rows):
        yy = 1.55 + i * 0.72
        if i:
            box(s, 0.5, yy - 0.12, 12.3, 0.02, fill="DDDDDD")
        text(s, 0.6, yy, 3.6, 0.6, n, size=16, bold=True, color=MAROON if i == 0 else INK)
        text(s, 4.3, yy, 4.2, 0.6, x, size=16, bold=i == 0, color=MAROON if i == 0 else INK)
        text(s, 8.7, yy, 4.2, 0.6, y, size=16, bold=i == 0, color=MAROON if i == 0 else INK)
    key(s, 6.45, "Together:", "the agent decides when to look; the index explains what it saw.")
    notes(s, "The index is more accurate and fully explainable, but it needs a minute of data and a memory. The agent "
             "decides on its own when it has seen enough, in about 12 to 17 seconds, and its reward is built from physics, "
             "but the decision rule is a network. They are complementary: the agent decides when to look, and the index "
             "terms explain why a driver was flagged.")


# 14 ────────────────────────────────────────────────────────────────────────
def explain(prs):
    s = frame(prs, "12. Explainable Over Time", "Score of one driver, second by second, split into its terms", "Explainability", 14)
    from datasets.windows import per_second_terms
    u = per_second_terms(pd.read_csv(os.path.join(DATA, "clean", "uah.csv.gz")))
    trips = sorted(u["vid"].unique())
    pick = [t for t in trips if "D2" in t and "MOTORWAY" in t]
    aggr = next(t for t in pick if "AGGRESSIVE" in t)
    norm = next(t for t in pick if "NORMAL" in t)
    W = np.array([0.35, 0.15, 0.40, 0.10])

    def contrib(trip):
        p = u[u["vid"] == trip].sort_values("t")
        T = np.c_[(p["speed_kmh"] / 150).clip(upper=1) ** 2, (p["accel"].abs() / 5).clip(upper=1),
                  p["t_prox2"], p["t_wave"]]
        T = pd.DataFrame(np.nan_to_num(T) * W * 100).rolling(60, min_periods=10).mean().to_numpy()
        return (p["t"] - p["t"].iloc[0]).to_numpy() / 60, T

    def plot(ax):
        cols = [M, "#D98C8C", "#555555", "#BBBBBB"]
        labs = ["speed", "acceleration", "gap", "lane"]
        for k, (trip, ls) in enumerate(((aggr, "aggressive trip"), (norm, "normal trip"))):
            t, T = contrib(trip)
            if k == 0:
                ax.stackplot(t, T.T, colors=cols, labels=labs, alpha=0.9)
            else:
                ax.plot(t, T.sum(1), color="#111111", lw=2, ls="--", label="normal trip (total)")
        ax.set_xlabel("minutes into the trip", fontsize=12)
        ax.set_ylabel("index (60 s average)", fontsize=12)
        ax.legend(frameon=False, fontsize=10, ncol=5, loc="upper left")
        ax.set_ylim(0, None)
    picture(s, plot, "explain.png", 0.4, 1.3, 9.0, (9.0, 4.7))
    heading(s, 9.7, 1.5, "How to read it", w=3.4)
    bullets(s, 9.7, 2.0, 3.4, ["coloured: aggressive trip, each term's share", "dashed: same driver, normal trip",
                               "the gap term drives most of the difference", "a flag can always be traced to a term"],
            size=14, gap=0.85)
    key(s, 6.45, "Key insight:", "the score is not a black box: every point of it comes from a named, physical term.")
    notes(s, "This is one UAH driver on the motorway. The coloured area is the aggressive trip: each colour is one term's "
             "contribution to the score, averaged over the last minute. The dashed line is the same driver on a normal "
             "trip. Most of the difference comes from following closely and from speed. Any flag can be traced back to the "
             "term that caused it, which is what makes the score explainable.")


# 15 ────────────────────────────────────────────────────────────────────────
def threshold(prs):
    s = frame(prs, "13. A Harsh Brake Should Be Harsh", "0.19 g (DriveSafe) is a normal stop", "Details", 15)
    b = csv("brake_threshold.csv")
    b = b[b["threshold_g"] >= 0.11]

    def bars(ax):
        x = np.arange(len(b))
        agg, nor = 100 * b["UAH_aggr_brakes_per_km_phone"], 100 * b["UAH_normal_brakes_per_km_phone"]
        ax.bar(x - 0.2, agg, 0.4, color=M, label="aggressive drivers")
        ax.bar(x + 0.2, nor, 0.4, color=LG, label="normal drivers")
        for i, (u_, v_) in enumerate(zip(agg, nor)):
            ax.text(i - 0.2, u_ + 0.6, f"{u_:.1f}", ha="center", fontsize=11, fontweight="bold")
            ax.text(i + 0.2, v_ + 0.6, f"{v_:.1f}", ha="center", fontsize=11, color="#555555")
        ax.set_xticks(x, [f"{t:g} g" for t in b["threshold_g"]], fontsize=12)
        ax.set_ylabel("harsh brakes per 100 km (UAH)", fontsize=12)
        ax.legend(frameon=False, fontsize=11)
    picture(s, bars, "brake.png", 0.4, 1.4, 6.8, (6.8, 4.3))
    bullets(s, 7.6, 1.8, 5.4, [[("0.19 g ≈ 1.9 m/s²: ", {"bold": True}), ("an ordinary stop", {})],
                               [("From 0.19 g up ", {"bold": True}), ("normal drivers never trigger it", {})],
                               [("At 0.30 g ", {"bold": True}), ("about 2 per 100 km, all from aggressive drivers", {})],
                               [("Too rare to score, ", {"bold": True}), ("so it adds nothing in the ablation", {})]],
            size=15, gap=0.8)
    key(s, 6.45, "Proposal:", "harsh brake = 0.30 g on a 10 Hz accelerometer, used as a safety flag, not a score term.")
    notes(s, "Dr. Daher pointed out that 0.19 g is not harsh. It is about 1.9 metres per second squared, a normal stop. "
             "Raising the threshold removes every event of normal drivers; what is left belongs to aggressive drivers only. "
             "But it becomes rare, about two per 100 km at 0.30 g, so it works as a safety flag rather than a score term. "
             "That is also why harsh brakes add nothing in the ablation.")


# 16 ────────────────────────────────────────────────────────────────────────
def conclusion(prs):
    s = frame(prs, "Conclusion and Next Steps", None, "Conclusion", 16)
    for i, (big, small) in enumerate((("91.7%", "AI_opt balanced accuracy\nvs DriveSafe 89.2%"),
                                      ("0.90", "formula on real German highD\n(no retraining)"),
                                      ("0.96", "other vehicles, city,\nshared views"))):
        x = 0.7 + i * 4.15
        text(s, x, 1.4, 3.8, 1.0, big, size=48, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
        text(s, x, 2.45, 3.8, 0.9, [[(l, {})] for l in small.split("\n")], size=15, color=GREY, align=PP_ALIGN.CENTER)
    heading(s, 0.45, 3.65, "Next", w=12)
    bullets(s, 0.6, 4.15, 12.3, ["German human labels (about 300 highD cars) to replace rule labels",
                                 "US → Germany → India with the same method; Beirut in SUMO",
                                 "cut off per road type; harsh events on a 10 Hz IMU",
                                 "paper: index + agent + other vehicles (IEEE ITSC / IC2AI)"], size=16, gap=0.55)
    key(s, 6.45, "Takeaway:", "a physics-shaped index that is accurate at home, explainable, and carries to new roads.")
    notes(s, "Three numbers: 91.7 percent against DriveSafe's 89.2 on real drivers, 0.90 on real German traffic without "
             "retraining, and 0.96 for classifying the cars around the ego when views are shared. Next: human labels on "
             "German cars, the same method on Indian data, a cut off per road type, and the paper.")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    title(prs)
    for fn in (journey, shapes, ai_opt, vs_sota, ablation, sensitivity, agent, kappa, others, generalize, germany,
               side_by_side, explain, threshold, conclusion):
        fn(prs)
    prs.save(out)
    print("written", out)


if __name__ == "__main__":
    main()
