"""
5 minute update for Dr. Daher (30 Nov 2026): speed shape, 0.19 g threshold, reward hacking, US to Germany plan,
plan for the final. Same style as scripts/build_weekly_nov15_v2.py.

    python scripts/build_update_nov30.py
writes ../30-11-2026/Weekly Update 30-11-2026.pptx
"""
import os
import sys

import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_weekly_nov15_v2 as S  # noqa: E402
from build_weekly_nov15_v2 import (DARK, GREY, INK, MAROON, SH, SW, WHITE, arrow, box, bullets, chart, eq,  # noqa: E402
                                   frame, heading, key, text)

DATA = S.DATA_DIR
OUT_DIR = os.path.abspath(os.path.join(DATA, "..", "..", "30-11-2026"))
OUT = os.path.join(OUT_DIR, "Weekly Update 30-11-2026.pptx")
S.TOTAL = 6


def title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    b = box(s, 0.25, 2.3, SW - 0.5, 1.3, fill=MAROON, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    b.adjustments[0] = 0.12
    text(s, 0.25, 2.3, SW - 0.5, 1.3, "Weekly Update: Shapes, Thresholds, Reward and Germany", size=30, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0, 4.2, SW, 0.5, "Hadi Al Shmaissani      Naseem Daher", size=20, align=PP_ALIGN.CENTER)
    text(s, 0, 4.85, SW, 0.8, [[("Department of Electrical and Computer Engineering", {})],
                               [("American University of Beirut  ·  30 November 2026", {})]], size=15, align=PP_ALIGN.CENTER)
    box(s, 0, SH - 0.36, SW, 0.36, fill=DARK)
    box(s, SW - 2.6, SH - 0.36, 2.6, 0.36, fill=MAROON)
    text(s, SW - 2.6, SH - 0.31, 2.3, 0.3, f"1 / {S.TOTAL}", size=11, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = ("Three tasks from last meeting: why the speed term is curved, the 0.19 g "
                                           "braking threshold, and the reward hacking. Then the plan for US to Germany.")


def speed(prs):
    s = frame(prs, "1. Choosing Every Shape at Once", "72 combinations: speed, acceleration, gap and lane changed together",
              "Shapes", 2)
    c = pd.read_csv(os.path.join(DATA, "shape_combos.csv")).sort_values("mean_of_tests", ascending=False)
    sup = {"0.5": "^0.5", "1": "", "2": "²", "3": "³", "4": "⁴"}

    def name(r):
        f = lambda sym, col: sym + sup[r[col].split("^")[1]]
        return f"{f('v', 'speed')} · {f('a', 'accel')} · {f('g', 'gap')} · {f('ℓ', 'lane')}"
    top = c.head(8).copy()
    worst = c.tail(1).copy()
    show = pd.concat([top, worst])

    def bars(ax):
        labels = [name(r) for _, r in show.iterrows()]
        labels[-1] = "worst: " + labels[-1]
        y = list(range(len(show)))[::-1]
        cols = ["#" + MAROON] + ["#8C8C8C"] * 7 + ["#D0D0D0"]
        ax.barh(y, show["mean_of_tests"], color=cols, height=0.62)
        for yi, v in zip(y, show["mean_of_tests"]):
            ax.text(v + 0.0007, yi, f"{v:.3f}", va="center", fontsize=11)
        ax.set_yticks(y, labels, fontsize=12)
        ax.set_xlim(0.80, 0.86)
        ax.set_xlabel("mean AUC of 4 tests (UAH, SUMO x2, highD)", fontsize=11)
    s.shapes.add_picture(chart(os.path.join(S.TMP, "speed.png"), bars, (6.6, 4.3)), Inches(0.4), Inches(1.4),
                         width=Inches(6.6))
    best = {k: c[c["speed"] == k]["mean_of_tests"].max() for k in ("v^1", "v^2", "v^3", "v^4")}
    heading(s, 7.4, 1.5, "What the data says", w=5.6)
    bullets(s, 7.4, 2.0, 5.6, [[("All top 8 ", {"bold": True}), ("use v² and g²", {})],
                               [("Best per speed shape: ", {"bold": True}),
                                (f"v {best['v^1']:.3f}, v² {best['v^2']:.3f}, v³ {best['v^3']:.3f}, v⁴ {best['v^4']:.3f}", {})],
                               [("Gap squared ", {"bold": True}), ("beats linear (0.850 vs 0.835)", {})],
                               [("Accel and lane shape ", {"bold": True}), ("change ≤ 0.002", {})]], size=15, gap=0.68)
    heading(s, 7.4, 4.95, "Winner (weights refit on the 0.05 grid)", size=15, w=5.6)
    eq(s, r"\mathrm{AI} = 100\,(0.35\,\hat v^{2} + 0.15\,\hat a + 0.40\,\hat g^{2} + 0.10\,\hat\ell)", 0, 5.5, size=20,
       left=7.4, boxed=True)
    key(s, 6.55, "Key insight:", "v³ wins only on UAH (0.865) but drops on German highD (0.877 vs 0.903); v² is best overall.")
    s.notes_slide.notes_text_frame.text = (
        "Instead of changing only the speed power, every shape was changed together: speed power 1 to 4, acceleration "
        "0.5, 1, 2, gap 1, 2, lane 0.5, 1, 2. That is 72 combinations. For each, the weights were refit and the formula "
        "was tested on four sets: real UAH drivers with each driver held out, two SUMO tests, and real German highD. The "
        "best combination is v squared, a, gap squared, lane, the same as last week. Speed and gap shape matter, "
        "acceleration and lane shape barely matter.")


def brake(prs):
    s = frame(prs, "2. Raising the Harsh-Braking Threshold", "0.19 g is a normal stop, not a harsh one", "Threshold", 3)
    b = pd.read_csv(os.path.join(DATA, "brake_threshold.csv"))
    b = b[b["threshold_g"] >= 0.11]

    def bars(ax):
        import numpy as np
        x = np.arange(len(b))
        agg, nor = 100 * b["UAH_aggr_brakes_per_km_phone"], 100 * b["UAH_normal_brakes_per_km_phone"]
        ax.bar(x - 0.2, agg, 0.4, color="#" + MAROON, label="aggressive drivers")
        ax.bar(x + 0.2, nor, 0.4, color="#B9B9B9", label="normal drivers")
        for i, (u, v) in enumerate(zip(agg, nor)):
            ax.text(i - 0.2, u + 0.6, f"{u:.1f}", ha="center", fontsize=11, fontweight="bold")
            ax.text(i + 0.2, v + 0.6, f"{v:.1f}", ha="center", fontsize=11, color="#555555")
        ax.set_xticks(x, [f"{t:g} g" for t in b["threshold_g"]], fontsize=12)
        ax.set_ylabel("harsh brakes per 100 km (UAH, phone)", fontsize=12)
        ax.legend(frameon=False, fontsize=11)
    s.shapes.add_picture(chart(os.path.join(S.TMP, "brake.png"), bars, (6.6, 4.2)), Inches(0.4), Inches(1.4),
                         width=Inches(6.6))
    heading(s, 7.4, 1.5, "Why 0.19 g is not harsh", w=5.6)
    bullets(s, 7.4, 2.0, 5.6, [[("0.19 g = 1.9 m/s²: ", {"bold": True}), ("an ordinary stop at a light", {})],
                               [("DriveSafe itself ", {"bold": True}), ("calls 0.19 g medium; its high level is 0.44 g", {})]],
            size=15, gap=0.72)
    heading(s, 7.4, 3.5, "Raising it (chart)", w=5.6)
    bullets(s, 7.4, 4.0, 5.6, [[("From 0.19 g up: ", {"bold": True}), ("normal drivers never trigger it", {})],
                               [("Every event left ", {"bold": True}), ("belongs to an aggressive driver", {})],
                               [("But it is rare: ", {"bold": True}), ("about 2 per 100 km at 0.30 g", {})]],
            size=15, gap=0.62)
    key(s, 6.55, "Proposal:", "harsh brake = 0.30 g (about 3 m/s²), used as a rare safety flag on a 10 Hz IMU, not as a score term.")
    s.notes_slide.notes_text_frame.text = (
        "0.19 g is about 1.9 m/s², which is a normal stop. DriveSafe calls it medium; its high level is 0.44 g. Raising "
        "the threshold removes every event of normal drivers: at 0.19 g and above, only aggressive drivers trigger it. "
        "The cost is that true harsh brakes are rare, about 2 per 100 km at 0.30 g, so they cannot rank drivers on their "
        "own. A harsh brake at 0.30 g is therefore a flag: when it fires, it is almost surely aggressive. It needs the "
        "phone accelerometer at 10 Hz; our 1 Hz GPS speed smooths these peaks away.")


def hacking(prs):
    s = frame(prs, "3. Reward Hacking in the PPO Agent", "The agent labels after 1 second without watching", "Reward", 4)
    r = {}
    for v, f in (("original", "ppo_after"), ("memory = watched seconds", "ppo_after_watched_mem")):
        p = os.path.join(DATA, f"{f}.csv")
        if os.path.exists(p):
            a = pd.read_csv(p)
            c = pd.read_csv(os.path.join(DATA, f"{f}_cars.csv"))
            r[v] = (a, c)
    heading(s, 0.45, 1.4, "What happened", w=6.0)
    bullets(s, 0.6, 1.9, 6.0, [[("71 to 97% of cars ", {"bold": True}), ("labelled at second 1 (median 1 s)", {})],
                               [("Fix 1, danger only in miss penalty: ", {"bold": True}), ("no change", {})],
                               [("Fix 2, thresholds on wobble and flow: ", {"bold": True}), ("no change", {})],
                               [("Real cause: ", {"bold": True}), ("the 5 min memory carried the trip's earlier minutes, and "
                                                                    "UAH labels whole trips, so second 1 already gave the answer", {})]],
            size=15, gap=0.8)
    heading(s, 7.0, 1.4, "Fix: memory only of what was watched", w=6.0)
    if "memory = watched seconds" in r:
        rows = [("", "before", "after")]
        a0, c0 = r["original"]
        a1, c1 = r["memory = watched seconds"]
        for name, key_ in (("UAH accuracy", "UAH"), ("highD accuracy", "highD"), ("German city (inD)", "inD")):
            v0 = a0[a0["test"].str.startswith(key_)]["balanced_accuracy"].iloc[0]
            v1 = a1[a1["test"].str.startswith(key_)]["balanced_accuracy"].iloc[0]
            rows.append((name, f"{100 * v0:.1f}%", f"{100 * v1:.1f}%"))
        rows.append(("labelled at second 1", f"{100 * (c0['seconds'] <= 1).mean():.0f}%", f"{100 * (c1['seconds'] <= 1).mean():.0f}%"))
        rows.append(("median seconds watched", f"{c0['seconds'].median():.0f}", f"{c1['seconds'].median():.0f}"))
        for i, (n, x, y) in enumerate(rows):
            yy = 1.95 + i * 0.55
            text(s, 7.1, yy, 2.9, 0.45, n, size=15, bold=i == 0 or False, color=INK if i else MAROON)
            text(s, 10.1, yy, 1.3, 0.45, x, size=15, bold=i == 0, color=GREY if i else MAROON, align=PP_ALIGN.CENTER)
            text(s, 11.5, yy, 1.4, 0.45, y, size=15, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
    else:
        text(s, 7.1, 2.0, 5.8, 1.0, "training: results to be added", size=15, color=GREY)
    text(s, 7.1, 5.4, 5.9, 0.9, "Now it watches 11 to 14 s on UAH and highways. City tracks are short (about 10 s), "
         "so it still decides early there and drops: next fix.", size=13, color=GREY)
    key(s, 6.55, "Key insight:", "an honest agent decides from what it watched; UAH 84.5% is the honest number.")
    s.notes_slide.notes_text_frame.text = (
        "After the last update the agent labelled most cars at the first second. Two fixes on the danger term changed "
        "nothing. The cause was the memory input: on UAH it carried the minutes of the trip before the agent started "
        "watching, and because UAH labels whole trips, that memory revealed the label. With memory limited to the seconds "
        "actually watched, the numbers on the right are the honest ones.")


def germany(prs):
    s = frame(prs, "4. US → Germany: How Do We Know the Answer?", "German data has no labels", "Generalization", 5)
    steps = [("Train", "labelled drivers\n(UAH, US)"), ("Apply", "German highway cars\n(highD, no labels)"),
             ("Check", "need a correct answer\nfor each German car")]
    w, gap, y = 3.4, 0.9, 1.45
    for i, (h, sub) in enumerate(steps):
        x = 0.9 + i * (w + gap)
        box(s, x, y, w, 0.7, fill=MAROON if i == 2 else None, line=INK)
        text(s, x, y, w, 0.7, h, size=18, color=WHITE if i == 2 else INK, bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, x, y + 0.8, w, 0.8, [[(t, {})] for t in sub.split("\n")], size=14, color=GREY, align=PP_ALIGN.CENTER)
        if i < 2:
            arrow(s, x + w, y + 0.35, x + w + gap, y + 0.35)
    text(s, 0.6, 3.25, 12.2, 0.5, "Today the German \"answer\" is a rule (headway < 0.9 s or 20% over the limit), "
         "which uses the same signals as the model: it grades its own homework.", size=15, color=INK)
    heading(s, 0.45, 3.95, "Four independent ways to get the answer", w=12)
    bullets(s, 0.6, 4.45, 12.3, [[("People label it: ", {"bold": True}), ("2 to 3 raters watch about 300 highD cars; keep the cars they agree on", {})],
                                 [("Effect on others: ", {"bold": True}), ("did the car cut in close and make the car behind brake hard?", {})],
                                 [("What it does next: ", {"bold": True}), ("does it break the rules later in its track?", {})],
                                 [("Simulation: ", {"bold": True}), ("SUMO autobahn drivers whose type we set ourselves", {})]],
            size=15, gap=0.48)
    key(s, 6.6, "Key insight:", "trust a German label only where these sources agree.")
    s.notes_slide.notes_text_frame.text = (
        "The model learns from labelled drivers and is then applied to German cars, which have no labels. To report an "
        "accuracy there, each German car needs a correct answer that does not come from the model's own signals. Four "
        "sources: human raters, the car's effect on its neighbours, its later behaviour, and simulated drivers with known "
        "types. A car counts as aggressive only where these agree.")


def final_plan(prs):
    s = frame(prs, "Plan for the Final Presentation", "From Dr. Daher's list", "Plan", 6)
    left = ["Revisit κ, the danger factor", "Classify the other vehicles (start from the 6 monitored cars)",
            "Close the open question on the original loop", "AI_opt: full terms and notation"]
    right = ["Ablation: remove one part at a time", "Parameter sensitivity and robustness",
             "Generalization: US → Germany → India", "KAN curves inside the reward; both approaches side by side"]
    bullets(s, 0.6, 1.6, 6.1, left, size=16, gap=0.85)
    bullets(s, 6.9, 1.6, 6.1, right, size=16, gap=0.85)
    key(s, 6.0, "Goal:", "a reliable, explainable index shown against the state of the art (target about 90%).")
    text(s, 0.45, 6.55, 12.4, 0.4, "Final presentation: December 9 to 10", size=15, color=GREY)
    s.notes_slide.notes_text_frame.text = "The remaining list for the final presentation, focused on results, generalization and robustness."


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    title(prs)
    for fn in (speed, brake, hacking, germany, final_plan):
        fn(prs)
    prs.save(OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
