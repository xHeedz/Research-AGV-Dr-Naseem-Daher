"""
Short summary decks for the weeks of VIPP 301A that had no slides (weeks 1, 10, 12, 13 and 14). Numbers come from data/.

    python scripts/build_weekly_summaries.py <target folder>
"""
import os
import sys

import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "vipp301_docs")]
import build_weekly_nov15_v2 as S  # noqa: E402
import figures as F  # noqa: E402
from build_weekly_nov15_v2 import (DARK, GREY, INK, MAROON, SH, SW, WHITE, arrow, box, bullets, eq, frame,  # noqa: E402
                                   heading, key, text)

F.plt.rcParams.update({"font.family": "Arial", "font.size": 12, "mathtext.fontset": "dejavusans"})
F.RED, F.OUT = "#" + MAROON, S.TMP
C, M = PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE
PALE = "F4E9E9"


def b(t):
    return (t, {"bold": True})


def t(x):
    return (x, {})


def deck(n, title, date, notes, slides, out):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    S.TOTAL = len(slides) + 1
    s = prs.slides.add_slide(prs.slide_layouts[6])
    r = box(s, 0.25, 2.3, SW - 0.5, 1.3, fill=MAROON, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    r.adjustments[0] = 0.12
    text(s, 0.25, 2.3, SW - 0.5, 1.3, title, size=32, color=WHITE, align=C, anchor=M)
    text(s, 0, 3.95, SW, 0.4, f"Summary of Week {n}", size=18, color=MAROON, bold=True, align=C)
    text(s, 0, 4.55, SW, 0.5, "Hadi Al Shmaissani      Naseem Daher", size=20, align=C)
    text(s, 0, 5.15, SW, 0.8, [[t("Department of Electrical and Computer Engineering")],
                               [t(f"American University of Beirut  ·  {date}")]], size=15, align=C)
    box(s, 0, SH - 0.36, SW, 0.36, fill=DARK)
    box(s, SW - 2.6, SH - 0.36, 2.6, 0.36, fill=MAROON)
    text(s, SW - 2.6, SH - 0.31, 2.3, 0.3, f"1 / {S.TOTAL}", size=11, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    for i, (fn, note) in enumerate(slides, 2):
        fn(prs, i).notes_slide.notes_text_frame.text = note
    prs.core_properties.title, prs.core_properties.author = title, "Hadi Al Shmaissani"
    prs.save(os.path.join(out, f"Week {n:02d} {title}.pptx"))


def pic(s, name, x, y, w):
    s.shapes.add_picture(os.path.join(S.TMP, name + ".png"), Inches(x), Inches(y), width=Inches(w))


def chain(s, items, y, w, h=1.0, gap=0.7, size=19, sub=15):
    x0 = (SW - (len(items) * w + (len(items) - 1) * gap)) / 2
    for i, (head, under, hot) in enumerate(items):
        x = x0 + i * (w + gap)
        box(s, x, y, w, h, fill=MAROON if hot else None, line=MAROON if hot else INK)
        text(s, x + 0.08, y, w - 0.16, h, head, size=size, color=WHITE if hot else INK, align=C, anchor=M)
        text(s, x, y + h + 0.15, w, 1.5, under, size=sub, color=GREY, align=C)
        if i < len(items) - 1:
            arrow(s, x + w, y + h / 2, x + w + gap, y + h / 2)


def stats(s, items, y, size=54):
    w = (SW - 0.9) / len(items)
    for i, (v, lab) in enumerate(items):
        text(s, 0.45 + i * w, y, w, 1.0, v, size=size, color=MAROON, bold=True, align=C)
        text(s, 0.65 + i * w, y + 1.05, w - 0.4, 1.0, lab, size=16, color=GREY, align=C)


# ── week 1 ──────────────────────────────────────────────────────────────────
def w1_index(prs, n):
    s = frame(prs, "Where the Spring Ended", "An index and an agent, both in simulation", "Starting point", n)
    heading(s, 0.45, 1.5, "The index of VIPP 201A", align=C)
    eq(s, r"\mathrm{AI}=\min\,[\,100\,(0.5\,\hat v^{2}+0.2\,\hat a+0.8\,(1-s/50)^{2}+0.4\,\hat\ell)\,,\ 100\,]", SW / 2, 2.1, size=25, boxed=True)
    heading(s, 0.45, 3.35, "Agreement of the agent with this formula", align=C)
    stats(s, [("91.0%", "highway"), ("81.6%", "city"), ("88.3%", "bad weather")], 3.95)
    key(s, 6.4, "Also shown:", "with 5% aggressive cars, the index of the normal cars around them rises by 6.8 points.")
    return s


def w1_gap(prs, n):
    s = frame(prs, "What These Numbers Do Not Show", "The agreement compares the formula with itself", "Assessment", n)
    for y, lab, hot in ((1.75, "formula, exact values", False), (3.55, "formula, noisy values", False)):
        box(s, 3.9, y, 3.4, 0.95, line=INK)
        text(s, 3.9, y, 3.4, 0.95, lab, size=18, align=C, anchor=M)
    box(s, 0.6, 2.65, 2.2, 0.95, line=INK)
    text(s, 0.6, 2.65, 2.2, 0.95, "simulated car", size=18, align=C, anchor=M)
    box(s, 8.6, 2.65, 3.9, 0.95, fill=MAROON)
    text(s, 8.6, 2.65, 3.9, 0.95, "agreement: 82 to 91%", size=18, color=WHITE, align=C, anchor=M)
    arrow(s, 2.8, 2.95, 3.9, 2.25)
    arrow(s, 2.8, 3.3, 3.9, 4.0)
    arrow(s, 7.3, 2.25, 8.6, 2.95)
    arrow(s, 7.3, 4.0, 8.6, 3.3)
    bullets(s, 0.6, 5.05, 12.2, [[b("Shown: "), t("the calculation tolerates noise")],
                                 [b("Not shown: "), t("a high index means an aggressive driver")]], size=20, gap=0.6)
    key(s, 6.4, "Open question:", "no real driver has been scored so far.")
    return s


def w1_plan(prs, n):
    s = frame(prs, "Plan: From Simulated to Real Drivers", "First with known behaviour, then in ordinary traffic", "Plan", n)
    chain(s, [("UAH-DriveSet", "6 drivers,\nsame routes driven normally,\ndrowsily and aggressively", True),
              ("Weights learned", "five drivers for training,\nthe sixth for the test", False),
              ("US-101", "NGSIM, freeway traffic\nrecorded from above,\nno labels", True)], 1.9, 3.0, 1.1, 0.9)
    heading(s, 0.6, 4.6, "Questions for the next weeks")
    bullets(s, 0.6, 5.1, 12.2, ["Does the index separate aggressive from normal driving in real people?",
                                "Are its values plausible in ordinary traffic, and how much noise can it tolerate?"], size=19, gap=0.6)
    key(s, 6.45, "Rule for this term:", "an unusually good number is explained before it is reported.")
    return s


# ── week 10 ─────────────────────────────────────────────────────────────────
def w10_reward(prs, n):
    s = frame(prs, "Extended Agent: Danger with Four Parts", "The waiting cost rises with the danger of the moment", "Reward", n)
    eq(s, r"d_t=\max\,[\,(1-\mathrm{TTC}/4)^{2},\ (1-\tau/1)^{2},\ \lambda_f\,f_t,\ \lambda_\ell\,\ell_t\,]", SW / 2, 1.6, size=27, boxed=True)
    x = [0.6, 3.75, 6.9, 10.05]
    for i, (h, u) in enumerate((("TTC", "seconds until\na collision"), ("τ", "headway to the\ncar ahead"), ("f", "speed above the\nsurrounding traffic"), ("ℓ", "lateral movement\nin the lane"))):
        box(s, x[i], 2.75, 2.7, 1.55, fill=PALE)
        text(s, x[i], 2.85, 2.7, 0.5, h, size=22, color=MAROON, bold=True, align=C)
        text(s, x[i], 3.4, 2.7, 0.8, u, size=15, align=C)
    for i, (lab, tex) in enumerate((("each second of waiting", r"-c_w\,(1+\kappa\,d_t)"), ("aggressive driver missed", r"-(1+\mu\,\max\,d_t)"))):
        text(s, 2.6, 4.8 + i * 0.65, 4, 0.5, lab, size=19, color=GREY)
        eq(s, tex, 0, 4.78 + i * 0.65, size=24, left=7.0)
    key(s, 6.4, "New inputs:", "score with the learned curves, mean of the last five minutes, cues of DriveSafe.")
    return s


def w10_result(prs, n):
    s = frame(prs, "Result: Better in Cities, Worse on Motorways", "Trained on UAH, balanced accuracy in %", "Result", n)
    names, old, new = ["UAH", "highD", "exiD", "inD", "rounD", "uniD"], [79.4, 90.9, 86.7, 52.2, 57.1, 50.0], [87.4, 81.8, 83.2, 87.8, 75.4, 83.9]
    F.grouped(names, {"before": old, "extended": new}, [F.GREY, F.RED], "w10", (40, 100), "balanced accuracy (%)", "{:.0f}", (9, 3.9))
    pic(s, "w10", 1.6, 1.35, 10.1)
    key(s, 6.45, "Reading:", "UAH gains 8 points, the three city recordings gain 18 to 36 points, both motorways lose.")
    return s


def w10_doubt(prs, n):
    s = frame(prs, "Why This Result Needs an Explanation", "More accurate and faster at the same time", "Assessment", n)
    stats(s, [("16.1 → 6.4 s", "watched on UAH\nbefore the label"), ("1.3 s", "watched in the city\nintersections of inD"), ("23 and 7", "rule breakers in\ninD and uniD")], 1.7, 44)
    heading(s, 0.6, 4.0, "Open after this week")
    bullets(s, 0.6, 4.5, 12.2, [[b("Speed: "), t("no driving behaviour is visible in one second, so the knowledge has another source")],
                                [b("Few cases: "), t("one error on uniD changes the result by 7 points")],
                                [b("Two changes at once: "), t("reward and inputs have to be tested separately")]], size=18, gap=0.58)
    key(s, 6.45, "Next step:", "find out what the agent knows in the first second.")
    return s


def w10_kan(prs, n):
    s = frame(prs, "For the Team: What a KAN Does", "Text shared with the other members on 22 November", "Teamwork", n)
    s.shapes.add_picture(os.path.join(HERE, "vipp301_docs", "tex", "fig", "kan_curves.png"), Inches(6.9), Inches(1.3), height=Inches(4.9))
    heading(s, 0.45, 1.5, "The idea", w=6)
    bullets(s, 0.45, 2.05, 6.2, [[b("Usual network: "), t("a number on every connection")], [b("KAN: "), t("a curve on every connection")]], size=18, gap=0.6)
    eq(s, r"\varphi(x)=w_b\,\mathrm{SiLU}(x)+\sum_i c_i\,B_i(x)", 0, 3.45, size=22, left=0.65)
    heading(s, 0.45, 4.35, "Use in this project", w=6)
    bullets(s, 0.45, 4.9, 6.2, [[t("The curve shows the shape of each term")], [t("A shape chosen by hand was corrected")]], size=18, gap=0.6)
    key(s, 6.4, "Figure:", "learned curve of each input, UAH in blue and simulated drivers in red.")
    return s


# ── week 12 ─────────────────────────────────────────────────────────────────
def w12_line(prs, n):
    s = frame(prs, "One Pattern Through Two Semesters", "Every result that looked too good had another cause", "Line of argument", n)
    for i, (v, what, why, fix) in enumerate((("100%", "agreement in the spring", "agent and reference read\nthe same values", "separate noisy sensors"),
                                             ("99%", "of US-101 drivers aggressive", "noisy acceleration\nand dense traffic", "acceleration over one second,\nterms relative to the traffic"),
                                             ("1 second", "until the agent was right", "its memory contained\nthe earlier trip", "memory of the watched\nseconds only"))):
        x = 0.6 + i * 4.15
        text(s, x, 1.45, 3.85, 0.9, v, size=44, color=MAROON, bold=True, align=C)
        text(s, x, 2.35, 3.85, 0.4, what, size=16, align=C)
        arrow(s, x + 1.92, 2.8, x + 1.92, 3.15)
        box(s, x, 3.2, 3.85, 1.05, line=INK)
        text(s, x, 3.2, 3.85, 1.05, why, size=16, align=C, anchor=M)
        arrow(s, x + 1.92, 4.25, x + 1.92, 4.65)
        box(s, x, 4.7, 3.85, 1.05, fill=MAROON)
        text(s, x, 4.7, 3.85, 1.05, fix, size=16, color=WHITE, align=C, anchor=M)
    key(s, 6.3, "Order of the final presentation:", "finding, explanation, correction, and what remained.")
    return s


def w12_leak(prs, n):
    s = frame(prs, "Reading: When the Answer Is in the Inputs", "Kapoor and Narayanan, 2023", "Leakage", n)
    stats(s, [("17", "fields of science with\nreported cases of leakage")], 1.5, 60)
    heading(s, 0.6, 3.65, "Question to ask for every input")
    text(s, 0.6, 4.15, 12, 0.5, "Could this value be known at the moment of the prediction?", size=22)
    bullets(s, 0.6, 5.0, 12.2, [[b("Shared values of the simulator: "), t("no")], [b("Memory of the trip before the agent starts to watch: "), t("no")]], size=19, gap=0.55)
    key(s, 6.35, "Result:", "both errors of this project belong to a known type.")
    return s


def w12_reward(prs, n):
    s = frame(prs, "Reading: Reward Design", "Skalse et al. 2022, Knox et al. 2023, Amodei et al. 2016", "Reward", n)
    chain(s, [("State", "what the agent knows", True), ("Policy", "wait or label", False), ("Reward", "correct label,\ncost of waiting", False)], 1.7, 2.9, 1.0, 1.0)
    text(s, 1.27, 3.6, 2.9, 0.4, "the fault was here", size=16, color=MAROON, bold=True, align=C)
    heading(s, 0.6, 4.35, "What the papers say")
    bullets(s, 0.6, 4.85, 12.2, ["Almost every simplified reward can be exploited in some way", "Published rewards for automated driving contain errors that can be found by inspection"], size=19, gap=0.58)
    key(s, 6.35, "In this project:", "the reward was correct, and the state gave the answer away.")
    return s


def w12_next(prs, n):
    s = frame(prs, "What Changes Because of the Reading", "Two statements are not yet supported well enough", "Consequences", n)
    for x, h, now, then in ((0.6, "One random seed", "The danger factor κ = 2 seems best\nwith 85.3% against 84.5% for κ = 5.", "Repeat the training\nwith three seeds"),
                            (6.9, "No interval", "AI_opt is 2.5 points better than DriveSafe\non 28 trips.", "Compute a 95% interval\nby resampling the trips")):
        box(s, x, 1.6, 5.85, 4.2, line=MAROON)
        text(s, x, 1.8, 5.85, 0.5, h, size=24, color=MAROON, bold=True, align=C)
        text(s, x + 0.2, 2.55, 5.45, 0.9, now, size=17, align=C)
        arrow(s, x + 2.92, 3.5, x + 2.92, 4.1)
        text(s, x + 0.2, 4.35, 5.45, 1.0, then, size=20, bold=True, align=C)
    key(s, 6.3, "Source:", "Henderson et al. 2018: the same algorithm can look like two algorithms with other seeds.")
    return s


# ── week 13 ─────────────────────────────────────────────────────────────────
def w13_shift(prs, n):
    s = frame(prs, "Reading: Why a Model Fails in Another Country", "Ben-David et al., 2010", "Domain shift", n)
    eq(s, r"\varepsilon_{new}\ \leq\ \varepsilon_{old}\ +\ d(old,\,new)\ +\ \lambda", 0, 1.65, size=28, left=0.6, boxed=True)
    bullets(s, 0.6, 2.75, 5.4, [[b("ε old: "), t("error at home")], [b("d: "), t("distance between the roads")], [b("λ: "), t("error of the best common model")]], size=18, gap=0.6)
    heading(s, 0.6, 4.8, "In this project", w=5.4)
    text(s, 0.6, 5.25, 5.4, 0.9, "Three quarters of the German cars are faster than any American car in the data.", size=17)
    pic(s, "us_germany", 6.4, 1.5, 6.5)
    key(s, 6.35, "Reading of the figure:", "free flowing traffic makes d smaller, and the curved terms recover.")
    return s


def w13_shared(prs, n):
    s = frame(prs, "Reading: Seeing Together", "V2VNet 2020, OPV2V 2022", "Shared perception", n)
    pic(s, "others", 0.45, 1.4, 7.4)
    heading(s, 8.2, 1.6, "Same observation", w=4.7)
    bullets(s, 8.2, 2.15, 4.8, [[b("Papers: "), t("cars that exchange views detect more objects")], [b("Project: "), t("three observers recognise an aggressive neighbour better than one")],
                                [b("Reason: "), t("the gap of a car in front is hidden from a single observer")]], size=17, gap=1.15)
    key(s, 6.35, "City:", "the AUC rises from 0.72 to 0.96 with three or more observers.")
    return s


def w13_questions(prs, n):
    s = frame(prs, "Questions to Expect in the Final Presentation", "With the answers prepared", "Preparation", n)
    qa = [("Is 91.7% caused by the memory?", "Partly. It is 87.6% without memory and 89.7% with one minute."),
          ("Why not train on German data?", "It has no labels. The aim is to carry a model to such roads."),
          ("Why does AI_opt transfer worse than the formula?", "Its cues follow the UAH speed limits."),
          ("Is the rule on highD a fair test?", "Not entirely. It uses speed and headway, as the index does.")]
    for i, (q, a) in enumerate(qa):
        y = 1.45 + i * 1.2
        box(s, 0.6, y, 5.6, 0.98, fill=MAROON)
        text(s, 0.75, y, 5.3, 0.98, q, size=17, color=WHITE, anchor=M)
        box(s, 6.2, y, 6.5, 0.98, fill=PALE)
        text(s, 6.4, y, 6.15, 0.98, a, size=17, anchor=M)
    key(s, 6.4, "Still missing:", "the interval for DriveSafe and the spread over random seeds.")
    return s


# ── week 14 ─────────────────────────────────────────────────────────────────
def w14_drivesafe(prs, n):
    s = frame(prs, "How Certain Is the Lead over DriveSafe?", "28 trips drawn again with replacement", "Uncertainty", n)
    pic(s, "drivesafe", 0.6, 1.4, 12.0)
    key(s, 5.95, "Difference to DriveSafe, last minute:", "+2.5 points, interval from −0.4 to +5.5.")
    key(s, 6.45, "Conclusion:", "AI_opt is on a level with DriveSafe. 28 trips do not prove that it is better.")
    return s


def w14_seeds(prs, n):
    s = frame(prs, "The Agent with Three Random Seeds", "κ = 2 and κ = 5 cannot be distinguished", "Random seeds", n)
    d = [pd.read_csv(os.path.join(F.D, "ppo_after_seeds.csv"))]
    for k, f in ((2.0, "ppo_after_watched_mem_k2"), (5.0, "ppo_after_watched_mem")):      # seed 0
        d.append(F.csv(f).assign(kappa=k, seed=0, test=lambda q: q["test"].str.split(",").str[0]))
    d = pd.concat(d)
    d = d[d["test"].isin(["UAH", "highD", "exiD"])]
    g = d.groupby(["kappa", "test"])["balanced_accuracy"].agg(["mean", "std", "count"])
    assert (g["count"] == 3).all()
    return s, g


def w14_cut(prs, n):
    s = frame(prs, "One Cut Off for Each Type of Road", "The ranking carries over, the limit does not", "Cut off", n)
    pic(s, "road_cutoffs", 0.45, 1.4, 7.6)
    heading(s, 8.5, 1.7, "Cut off of the index", w=4.4)
    r = pd.read_csv(os.path.join(F.D, "formula_road_cutoffs.csv")).set_index("road")["cut_road"]
    for i, (lab, v) in enumerate((("UAH", 33.0), ("German motorway", r["autobahn"]), ("highway", r["highway"]), ("city", r["urban"]))):
        text(s, 8.5, 2.35 + i * 0.75, 2.9, 0.5, lab, size=18, anchor=M)
        text(s, 11.3, 2.35 + i * 0.75, 1.4, 0.5, f"{v:.1f}", size=24, color=MAROON, bold=True, align=PP_ALIGN.RIGHT, anchor=M)
    key(s, 6.35, "City:", "with the limit from UAH no aggressive driver is recognised, with its own limit 94.1%.")
    return s


def w14_end(prs, n):
    s = frame(prs, "State at the End of the Term", "Corrections and next steps", "Outlook", n)
    heading(s, 0.6, 1.5, "Corrected while writing the report", w=5.8)
    bullets(s, 0.6, 2.05, 5.7, ["UAH drivers were told how to drive. DriveSafe did not label them.", "The lead over DriveSafe is likely and not certain.", "κ = 2 is not better than κ = 5."], size=18, gap=0.95)
    heading(s, 7.0, 1.5, "Next", w=5.8)
    for i, (a, c) in enumerate((("Labels by people", "about 300 cars of highD, several judges"), ("Lebanese roads", "own recordings"), ("Paper", "index, agent and other vehicles"))):
        y = 2.05 + i * 1.15
        box(s, 7.0, y, 5.7, 0.95, line=MAROON)
        text(s, 7.2, y, 5.3, 0.95, [[b(a)], [(c, {"size": 15, "color": GREY})]], size=18, anchor=M)
    key(s, 6.2, "Documentation:", "reports, notebooks, wiki, code and data of the term are complete.")
    return s


def main(out):
    os.makedirs(out, exist_ok=True)
    F.main()
    deck(1, "Starting Point and Plan", "21 September 2026", "Summary of the first week: the state of the project after the spring, what it shows, and the plan for real data.", [
        (w1_index, "The index adds four terms: speed, acceleration, gap to the car ahead and lateral deviation. In the spring an agent learned to reproduce its label. The agreement was 91.0 percent on the highway, 81.6 in the city and 88.3 in bad weather. The shockwave study showed that a small share of aggressive cars raises the index of the normal cars around them by 6.8 points."),
        (w1_gap, "Reference and agent use the same formula. The only difference is the noise on the inputs. The agreement therefore measures how stable the calculation is. It does not say whether a person would call the driver aggressive. That needs real drivers with known behaviour."),
        (w1_plan, "UAH comes first, since the behaviour of every trip is known. The weights are learned from five drivers and tested on the sixth. US-101 comes second. It has no labels and shows whether the values are plausible in ordinary traffic. The rule for the term comes from the 100 percent agreement of the spring, which had been caused by shared values.")], out)
    deck(10, "Extended Agent and a Doubtful Result", "23 November 2026", "Summary of week 10: the extended reward and inputs of the agent, its result, and the reasons for doubt.", [
        (w10_reward, "The danger of a second is the largest of four quantities. Time to collision and headway describe the risk of an accident. Speed above the traffic and movement in the lane describe unusual behaviour. Waiting costs more in danger, and a missed aggressive driver costs more when that driver was dangerous."),
        (w10_result, "UAH rises from 79.4 to 87.4 percent. The city recordings inD, rounD and uniD had been close to chance and rise to between 75 and 88 percent. highD falls from 90.9 to 81.8 percent and exiD from 86.7 to 83.2 percent, since the agent relies less on the gap."),
        (w10_doubt, "In all earlier experiments a better result needed more time. Here the agent became better and faster. In one second only a speed and a distance can be observed. The city results rest on very few rule breakers. The cause was found in the following week: the memory contained the part of the trip before the agent began to watch."),
        (w10_kan, "A KAN places a learned curve on every connection, built from a fixed function and several splines. The curves can be read like a graph. In this project the curve for speed bends upwards, while the curve for acceleration on UAH is straight. The text for the team explained the idea, the parts of a curve, the settings and the result.")], out)
    deck(12, "From Results to an Argument", "7 December 2026", "Summary of week 12: the line of argument of the final presentation and the reading on leakage and reward design.", [
        (w12_line, "Three results looked too good. In the spring the agreement was 100 percent because both sides read the same values. In September almost every driver on US-101 was labelled aggressive, because of noisy acceleration and dense traffic. In November the agent was right after one second, because its memory contained the earlier trip. The final presentation follows this pattern."),
        (w12_leak, "Kapoor and Narayanan collect cases from 17 fields in which information about the answer entered the inputs. Their test is simple: an input is allowed only when it could be known at the moment of the prediction. The shared values and the memory of the trip both fail this test."),
        (w12_reward, "Skalse et al. show that almost every simplified reward can be exploited. Knox et al. examine published rewards for automated driving and find errors by inspection. In this project the reward described the right aim. The state contained the answer, so the fastest label was also the best one."),
        (w12_next, "Two statements need better evidence. The preference for kappa equal to 2 rests on one seed. The lead over DriveSafe rests on 28 trips. Both are repeated in the last week of the term, with three seeds and with intervals from resampled trips.")], out)
    deck(13, "Transfer, Shared Views and Likely Questions", "14 December 2026", "Summary of week 13: reading on domain shift and shared perception, and the questions prepared for the final presentation.", [
        (w13_shift, "Ben-David et al. bound the error on a new domain by three parts: the error on the old domain, the distance between the domains, and the error of the best common model. American jams and German motorways are far apart in speed. Simulated free flow brings them closer. With the square of the speed, the AUC on highD rises from 0.84 to 0.92, and with the cube from 0.74 to 0.91."),
        (w13_shared, "V2VNet and OPV2V study cars that exchange what they perceive. The test with neighbours shows the same effect. One observer reaches an AUC of 0.87 on the highway, 0.80 on the motorway and 0.72 in the city. With three or more observers the values are 0.92, 0.85 and 0.96. All of this comes from simulation."),
        (w13_questions, "Four questions with short answers. The memory explains a part of the result. German data has no labels. The cues of DriveSafe follow the speed limit and do not carry over. The rule on highD uses speed and headway, so it tests the transfer and not the recognition of aggressive drivers.")], out)

    def seeds(prs, n):
        s, g = w14_seeds(prs, n)
        tests = ["UAH", "highD", "exiD"]
        fig, ax = F.plt.subplots(figsize=(7.4, 3.9))
        for j, (k, col) in enumerate(((2.0, F.GREY), (5.0, F.RED))):
            x = [i + (j - 0.5) * 0.36 for i in range(3)]
            m, e = [100 * g.loc[(k, q), "mean"] for q in tests], [100 * g.loc[(k, q), "std"] for q in tests]
            ax.bar(x, m, 0.34, yerr=e, color=col, label=f"κ = {k:.0f}", error_kw=dict(ecolor=F.INK, lw=1.2, capsize=4))
            for a, v, u in zip(x, m, e):
                ax.text(a, v + u + 0.25, f"{v:.1f}", ha="center")
        ax.set_xticks(range(3), tests)
        ax.set(ylim=(70, 90), ylabel="balanced accuracy (%)")
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
        F.save(fig, "seeds")
        print(100 * g)
        pic(s, "seeds", 0.45, 1.4, 7.9)
        heading(s, 8.7, 1.9, "Final agent on UAH", w=4.3)
        text(s, 8.7, 2.4, 4.3, 0.9, "84.7 ± 0.8%", size=36, color=MAROON, bold=True)
        text(s, 8.7, 3.2, 4.3, 0.5, "after 17 seconds on average", size=16, color=GREY)
        text(s, 8.7, 4.2, 4.2, 1.2, "The lead of κ = 2 in November came from a single seed.", size=18)
        key(s, 6.35, "Conclusion:", "the accuracy is stable, and the choice of κ hardly matters.")
        return s
    deck(14, "Closing the Open Questions", "18 December 2026", "Summary of week 14: the uncertainty of the main results, cut offs for each road, and the state at the end of the term.", [
        (w14_drivesafe, "Windows of the same trip are not independent, so whole trips are drawn again with replacement. AI_opt reaches 91.7 percent and DriveSafe over the last minute 89.2 percent. AI_opt is ahead in 95.4 percent of the samples, and the interval of the difference includes zero. The DriveSafe score for the trip so far is higher, 95.7 percent, with a longer memory."),
        (seeds, "The agent was trained again with further seeds. Over three seeds kappa equal to 5 gives 84.7 percent on UAH and kappa equal to 2 gives 84.3 percent. The error bars are one standard deviation. The difference is smaller than the spread, so kappa does not matter much."),
        (w14_cut, "The formula ranks drivers well on every road. The limit between normal and aggressive depends on the road, since speeds and gaps differ. With the limit from UAH the balanced accuracy is 65.4 percent on the highway and 50 percent in the city. With one limit for each road it is 89.2 and 94.1 percent."),
        (w14_end, "Three statements from earlier material are corrected. The UAH drivers received an instruction, and DriveSafe only recorded and scored them. The lead over DriveSafe is not certain. The preference for kappa equal to 2 has no basis. The next steps are labels by people for German cars, recordings in Lebanon, and the paper.")], out)


if __name__ == "__main__":
    main(sys.argv[1])
