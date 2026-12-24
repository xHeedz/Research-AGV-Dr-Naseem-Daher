"""
Weekly update for Dr. Daher (15 Nov 2026), restyled after a lab mate's deck: maroon title bar with subtitle, dark
footer with section and page, and a different layout per slide (diagram, centered equations, chart, bullets).

    python scripts/build_weekly_nov15_v2.py
writes ../15-11-2026/Weekly Update.pptx
"""
import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from paths import DATA_DIR  # noqa: E402

OUT_DIR = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "15-11-2026"))
OUT = os.path.join(OUT_DIR, "Weekly Update.pptx")
MAROON, DARK, INK, GREY, WHITE = "8B1517", "2E2E2E", "111111", "6B6B6B", "FFFFFF"
SW, SH = 13.333, 7.5
TMP = tempfile.mkdtemp()
HM = pd.read_csv(os.path.join(DATA_DIR, "happy_medium.csv"), index_col=0)["auc"]
TOTAL = 8


def rgb(h):
    return RGBColor.from_string(h)


def text(s, x, y, w, h, runs, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """runs: str, or list of paragraphs, each a list of (text, {bold, color, size})"""
    b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = [[(runs, {})]] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        for t, o in para:
            r = p.add_run()
            r.text = t
            r.font.name = "Arial"
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
    return b


def box(s, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        r.fill.solid()
        r.fill.fore_color.rgb = rgb(fill)
    else:
        r.fill.background()
    if line:
        r.line.color.rgb = rgb(line)
        r.line.width = Pt(1.5)
    else:
        r.line.fill.background()
    r.shadow.inherit = False
    return r


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(INK)
    c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def eq(s, tex, cx, y, size=26, boxed=False, left=None, color=INK, top_center=None):
    """typeset equation (matplotlib mathtext) centered at cx (or starting at left), top at y; returns height"""
    path = os.path.join(TMP, f"eq{abs(hash((tex, size, color)))}.png")
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=size, color="#" + color)
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    w, h = (v / 300 for v in Image.open(path).size)
    x = left if left is not None else cx - w / 2
    if top_center is not None:
        y = top_center - h / 2
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    if boxed:
        box(s, x - 0.12, y - 0.08, w + 0.24, h + 0.16, line=INK)
    return h


def frame(prs, title, subtitle, section, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box(s, 0, 0, SW, 1.15 if subtitle else 0.95, fill=MAROON)
    text(s, 0.35, 0.18, 12.5, 0.6, title, size=30, color=WHITE)
    if subtitle:
        text(s, 0.35, 0.72, 12.5, 0.35, subtitle, size=16, color=WHITE)
    box(s, 0, SH - 0.36, SW, 0.36, fill=DARK)
    box(s, SW - 2.6, SH - 0.36, 2.6, 0.36, fill=MAROON)
    text(s, 0.3, SH - 0.31, 6, 0.3, section, size=11, color=WHITE)
    text(s, SW - 2.6, SH - 0.31, 2.3, 0.3, f"{n} / {TOTAL}", size=11, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    return s


def heading(s, x, y, t, size=20, align=PP_ALIGN.LEFT, w=12.4):
    text(s, x, y, w, 0.4, t, size=size, color=MAROON, bold=True, align=align)


def bullets(s, x, y, w, items, size=20, gap=0.62):
    for i, it in enumerate(items):
        yy = y + i * gap
        box(s, x, yy + 0.1, 0.16, 0.16, fill=MAROON, shape=MSO_SHAPE.OVAL)
        runs = [it] if isinstance(it[0], tuple) else [[(it, {})]] if isinstance(it, str) else [it]
        text(s, x + 0.35, yy, w - 0.35, gap, runs, size=size)


def key(s, y, lead, rest):
    text(s, 0.45, y, 12.4, 0.5, [[(lead + " ", {"bold": True}), (rest, {})]], size=19)


# ── slides ──────────────────────────────────────────────────────────────────
def s_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    b = box(s, 0.25, 2.3, SW - 0.5, 1.3, fill=MAROON, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    b.adjustments[0] = 0.12
    text(s, 0.25, 2.3, SW - 0.5, 1.3, "Driver Aggressiveness: Reward, Knobs and Germany", size=32, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0, 4.2, SW, 0.5, "Hadi Al Shmaissani      Naseem Daher", size=20, align=PP_ALIGN.CENTER)
    text(s, 0, 4.85, SW, 0.8, [[("Department of Electrical and Computer Engineering", {})],
                               [("American University of Beirut", {})]], size=15, align=PP_ALIGN.CENTER)
    box(s, 0, SH - 0.36, SW, 0.36, fill=DARK)
    box(s, SW - 2.6, SH - 0.36, 2.6, 0.36, fill=MAROON)
    text(s, SW - 2.6, SH - 0.31, 2.3, 0.3, f"1 / {TOTAL}", size=11, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)


def s_overview(prs, n):
    s = frame(prs, "Where I Am", "Semester overview", "Overview", n)
    steps = [("Data", ["UAH (real, labelled", "by DriveSafe)", "NGSIM (US)", "SUMO drivers"]),
             ("Index", ["4 kinematic terms", "+ TTC, limit, traffic,", "IDM (physics)", "shapes from the KAN"]),
             ("Agent", ["PPO: watch or label", "risk reward", "experts per road (FSM)", "Gaussian, inverse RL"]),
             ("Transfer", ["German roads (highD)", "reward knobs", "conditions and cues", "(next)"])]
    w, gap, y = 2.6, 0.55, 2.0
    x0 = (SW - (4 * w + 3 * gap)) / 2
    for i, (head, lines) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(s, x, y, w, 1.0, line=INK)
        text(s, x, y, w, 1.0, head, size=22, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x, y + 1.25, w, 1.9, [[(t, {})] for t in lines], size=15, color=GREY, align=PP_ALIGN.CENTER)
        if i < 3:
            arrow(s, x + w, y + 0.5, x + w + gap, y + 0.5)
    key(s, 4.75, "Results so far (UAH AUC):", "0.89 formula · 0.91 + new signals · 0.91 KAN formula · 0.93 KAN + "
        "5 min memory · 0.96 happy medium")
    key(s, 5.65, "Agent accuracy:", "80% on SUMO drivers · 79% on real UAH drivers (held out)")
    key(s, 6.2, "Goal:", "train on one data set, score drivers correctly in another country.")


def s_rewards(prs, n):
    s = frame(prs, "Current Reward Functions", "What each agent is paid for", "Reward", n)
    heading(s, 0.45, 1.4, "PPO labelling agent (current, risk reward)")
    rows = [("each second watched", r"r = -\,c_w\,(1+\kappa\, d_t)"), ("correct / wrong label", r"r = +1 \quad / \quad -1"),
            ("missed aggressive driver", r"r = -\left(1+\mu\,\max_{t'\leq t} d_{t'}\right)")]
    for i, (lab, tex) in enumerate(rows):
        y = 2.0 + i * 0.72
        text(s, 0.9, y + 0.08, 4.0, 0.5, lab, size=18, color=GREY)
        eq(s, tex, 0, y, size=24, left=5.2)
    eq(s, r"d_t = \max\left[(1-\mathrm{TTC}/4)^2,\ (1-\tau/1)^2\right] \in [0,1], \qquad c_w = 0.002,\ \kappa = 5,\ \mu = 2",
       SW / 2, 4.3, size=19)
    heading(s, 0.45, 5.05, "Gaussian agent: a score μ (0 calm → 1 aggressive) + a confidence σ")
    eq(s, r"r = \frac{1}{10}\,\max\left(\log \mathcal{N}(z;\,\mu,\sigma^2),\,-10\right)", SW / 2, 5.55, size=24)


def chart(path, fn, size=(6.4, 4.2)):
    fig, ax = plt.subplots(figsize=size)
    fn(ax)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def s_germany(prs, n):
    s = frame(prs, "Step 1: My Agent on the German Datasets", "PPO trained on the labelled UAH drivers, run on German cars as it is",
              "Generalization", n)
    box(s, 0.45, 1.35, 12.45, 0.75, fill="F4E9E9")
    text(s, 0.65, 1.42, 12.1, 0.65,
         [[("German label per car (no real labels exist): ", {"bold": True}),
           ("aggressive if it breaks a rule in at least half of its seconds (headway < 0.9 s or 20% over the limit). "
            "The agent watches the same seconds and labels each car.", {})]], size=15)
    r = pd.read_csv(os.path.join(DATA_DIR, "ppo_uah_to_german.csv"))
    names = ["highD\nautobahn", "exiD\nramps", "inD\njunctions", "rounD\nroundabout",
             "uniD\ncampus"]

    def bars(ax):
        v = 100 * r["balanced_accuracy"].to_numpy()[1:]
        cols = ["#C9878A", "#C9878A", "#" + MAROON, "#" + MAROON, "#" + MAROON]
        b = ax.bar(range(len(v)), v, color=cols, width=0.62)
        for rr, val in zip(b, v):
            ax.text(rr.get_x() + rr.get_width() / 2, val + 1, f"{val:.0f}%", ha="center", fontsize=13, fontweight="bold")
        ax.axhline(50, color="#999999", ls=":", lw=1.2)
        ax.text(1.5, 51.5, "guessing", ha="center", fontsize=9, color="#777777")
        ax.set_xticks(range(len(v)), names, fontsize=10.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("balanced accuracy (%)", fontsize=12)
    s.shapes.add_picture(chart(os.path.join(TMP, "german_ppo.png"), bars, (7.2, 4.3)), Inches(0.4), Inches(2.25),
                         width=Inches(7.2))
    heading(s, 7.9, 2.3, "What happens", w=5.0)
    bullets(s, 7.9, 2.8, 5.0, [[("City roads drop to ~50% (guessing): ", {"bold": True}),
                                ("it catches 0 to 15% of rule breakers. This is the real drop (UAH: 79%).", {})],
                               [("Highways look better (87 to 91%), but are inflated: ", {"bold": True}),
                                ("the German label is itself 'headway < 0.9 s', and the agent's main input is the gap, "
                                 "so it partly reads the answer.", {})]],
            size=15, gap=1.35)
    heading(s, 7.9, 5.45, "Example cars (highD)", size=16, w=5.0)
    text(s, 7.9, 5.85, 5.0, 0.5, "car 20_64: normal → normal  ·  car 37_940: normal → aggressive", size=13, color=GREY)
    key(s, 6.55, "Key insight:", "no transfer to city roads; on highways the label gives the answer away.")


def s_formulations(prs, n):
    s = frame(prs, "Step 2: DriveSafe vs Mine", "Their scoring and my index, written out", "Formulations", n)
    heading(s, 0.45, 1.35, "DriveSafe: 7 sub-scores → total → 3 ratios", w=6.6)
    rows = [r"S_{acc} = 100 - 42\,n_L - 159\,n_M", r"S_{brake} = 100 - 45\,n_L - 191\,n_M - 823\,n_H",
            r"S_{turn} = 100 - 73\,n_L - 313\,n_M", r"S_{weave} = 100\,\max(0,\ 1 - 2\,n_{slow}/n_{lc})",
            r"S_{drift} \approx 91 - 117\,p_{off}", r"S_{speed} \approx 95 - 1.7\,\%_{>15\%}",
            r"S_{follow} \approx 100 - 2.9\,\%_{<0.5\,s}", r"S_{total} = \frac{1}{7}\sum S_i",
            r"R_{aggr} \approx 1.02 - 0.0048\,S_{speed} - 0.0044\,S_{follow}",
            r"R_{drowsy} \approx 0.91 - 0.0036\,S_{weave} - 0.0055\,S_{drift}",
            r"R_{normal} = 1 - R_{aggr} - R_{drowsy}"]
    for i, t in enumerate(rows):
        eq(s, t, 0, 1.85 + i * 0.43, size=15, left=0.7)
    text(s, 0.7, 6.6, 6.3, 0.4, "n = events per km (L/M/H = low/medium/high); recovered from the UAH files", size=12,
         color=GREY)
    box(s, 7.25, 1.4, 0.02, 5.4, fill="CCCCCC")
    heading(s, 7.55, 1.35, "Mine: one index, shapes from the KAN", w=5.4)
    eq(s, r"\mathrm{AI} = 100\,(0.40\,\hat v^3 + 0.10\,\hat a + 0.40\,\hat g + 0.10\,\hat\ell)", 0, 2.0, size=19,
       left=7.6, boxed=True)
    for i, t in enumerate([r"\hat v = \min(v/150,\ 1)", r"\hat a = \min(|a|/5,\ 1)",
                           r"\hat g = \alpha(1 - s/50)^2 + (1-\alpha)(1 - \tau/3)^2", r"\hat\ell = \min(|y|/1.5,\ 1)"]):
        eq(s, t, 0, 2.95 + i * 0.48, size=16, left=7.7)
    heading(s, 7.55, 4.95, "Why v³ and |a| (KAN, briefly)", size=16, w=5.4)
    text(s, 7.6, 5.35, 5.3, 1.3, [[("1  learn one curve per signal", {})], [("2  match it to x, x², x³, √x, |x|", {})],
                                  [("3  speed curves up (v³), acceleration is straight (|a|)", {})]], size=14)


def s_happy(prs, n):
    s = frame(prs, "Step 2: The Happy Medium", "Mine and theirs together, plus memory", "Formulations", n)
    eq(s, r"\mathrm{AI}_{HM} = f\left(\tilde{\hat v}^3,\ \tilde{\hat a},\ \tilde{\hat g},\ \tilde{\hat\ell}\ \ ;\ \ "
          r"\%_{>15\%},\ \%_{<0.5\,s},\ n_{brake},\ n_{accel}\right)", SW / 2, 1.45, size=24, boxed=True)
    text(s, 2.4, 2.25, 4.0, 0.4, "mine, with 5 min memory (~)", size=14, color=GREY, align=PP_ALIGN.CENTER)
    text(s, 6.9, 2.25, 4.2, 0.4, "DriveSafe cues", size=14, color=GREY, align=PP_ALIGN.CENTER)
    H = pd.read_csv(os.path.join(DATA_DIR, "happy_medium_kan.csv"), index_col=0)["auc"]
    order = ["theirs (DriveSafe cues)", "mine (KAN formula)", "mine + 5 min memory", "DriveSafe app (last minute)",
             "mine + theirs", "happy medium (mine + theirs + memory)"]

    def bars(ax):
        v = [H[k] for k in order]
        cols = ["#B9B9B9", "#B9B9B9", "#B9B9B9", "#555555", "#C9878A", "#" + MAROON]
        ax.barh(range(len(order)), v, color=cols, height=0.62)
        for i, x in enumerate(v):
            ax.text(x + 0.002, i, f"{x:.3f}", va="center", fontsize=13, fontweight="bold")
        ax.set_yticks(range(len(order)), order, fontsize=12)
        ax.set_xlim(0.85, 0.99)
        ax.set_xlabel("AUC, aggressive vs normal (same UAH one-minute windows)", fontsize=12)
    s.shapes.add_picture(chart(os.path.join(TMP, "happy.png"), bars, (10.5, 3.7)), Inches(1.2), Inches(2.85),
                         width=Inches(10.5))
    key(s, 6.55, "Key insight:", "neither alone is best; together they beat DriveSafe itself (0.963 vs 0.942).")


def s_knobs(prs, n):
    s = frame(prs, "The Hard Part: Reward Knobs", "Where each knob sits in the reward, and what turning it up does",
              "Knobs", n)
    rows = [("each second watched", r"r = -\,c_w\,(1+\kappa\,d_t)"),
            ("missed aggressive driver", r"r = -\left(1+\mu\,\max\ d_t\right)"),
            ("danger of a second", r"d_t = \max\left[(1-\mathrm{TTC}/T_0)^2,\ (1-\tau/h_0)^2\right]")]
    for i, (lab, tex) in enumerate(rows):
        y = 1.35 + i * 0.62
        text(s, 0.7, y + 0.07, 3.6, 0.5, lab, size=16, color=GREY)
        eq(s, tex, 0, y, size=21, left=4.2)
    text(s, 9.6, 1.45, 3.4, 1.2, "right label +1, wrong −1 (no knob)", size=14, color=GREY)
    items = [(r"c_w", "price of every second watched", "↑ waiting costs more → decides sooner",
              "0.0005: 32 s, 81% · 0.008: 15 s, 76%"),
             (r"\kappa", "how much danger raises that price", "↑ in danger it labels faster",
              "small (1 dangerous car on the autobahn)"),
             (r"\mu", "extra cost of missing a dangerous driver", "↑ flags more as aggressive, more false alarms",
              "μ 0 → 4: normal correct 58% → 54%"),
             (r"h_0", "what headway counts as danger", "↑ (1 s → 1.8 s for Germany) more seconds count as danger",
              "proposed, not tested")]
    heading(s, 0.45, 3.3, "knob", size=14, w=1.3)
    heading(s, 2.0, 3.3, "in the reward  ·  turning it up", size=14, w=6.0)
    heading(s, 8.9, 3.3, "tested", size=14, w=4.0)
    for i, (sym, where, up, status) in enumerate(items):
        y = 3.75 + i * 0.62
        box(s, 0.45, y, 1.3, 0.5, fill=MAROON)
        eq(s, sym, 0.45 + 0.65, 0, size=20, color=WHITE, top_center=y + 0.25)
        text(s, 2.0, y + 0.02, 6.7, 0.55, [[(where + ":  ", {"bold": True}), (up, {})]], size=14)
        text(s, 8.9, y + 0.05, 4.1, 0.5, status, size=13, color=MAROON if not status.startswith("proposed") else GREY)
    text(s, 0.45, 6.3, 12.4, 0.5, [[("Not in the reward: ", {"bold": True}),
                                    ("formula weights (speed vs traffic, lane wobble) change what the agent sees: +8 and +1 points",
                                     {})]], size=15)
    text(s, 0.45, 6.75, 12.4, 0.35, "All knobs are inputs of one agent trained over random values: set them for Germany "
         "without retraining.", size=13, color=GREY)


def s_cues(prs, n):
    s = frame(prs, "Next: Conditions and Cues", "Each one as a formula, and where it enters the model", "Cues", n)
    items = [("Open speed (no limit)", r"x_{lim} = \mathrm{clip}\left(\frac{v - v_{lim}}{0.3\,v_{lim}},\,0,\,1\right)"
              r"\ \ \mathrm{if\ a\ limit\ exists;\ otherwise\ left\ out}"),
             ("Go with the flow", r"x_{flow} = \mathrm{clip}\left(\frac{v - \bar v}{0.3\,\max(\bar v,\,10)},\,0,\,1\right)"
              r"\ \ \bar v = \mathrm{traffic\ around}"),
             ("Jittery driver", r"x_{jit} = n_{brake}\,/\,\mathrm{km}, \quad n_{brake} = \#\{a < -0.19\,g\}"),
             ("Rain", r"w \in \{0, 1\}\ \mathrm{input;\ drivers\ slower\ (\times 0.8),\ softer\ braking\ (\times 0.7)}")]
    for i, (lab, t) in enumerate(items):
        y = 1.4 + i * 0.82
        heading(s, 0.45, y, lab, size=17, w=4.0)
        eq(s, t, 0, y - 0.05, size=18, left=4.0)
    heading(s, 0.45, 4.75, "Where they enter", size=17)
    eq(s, r"\mathrm{AI} = 100\,\sum_{k \in \mathcal{K}} w_k\,x_k\ \ /\ \sum_{k\in\mathcal{K}} w_k, \quad "
          r"\mathcal{K} = \mathrm{known\ terms}", 0, 4.65, size=20, left=4.0)
    text(s, 4.0, 5.35, 9.0, 0.6, "no limit → x_lim unknown → dropped and the weights rescale; the flow term carries the "
         "speed. The agent gets the same terms as inputs.", size=14, color=GREY)
    text(s, 0.45, 6.0, 12.4, 0.5, [[("Simulated check: ", {"bold": True}),
                                    ("autobahn 73% → 81% with speed judged against limit and traffic; rain 82% → 69%, "
                                     "75% with a rain expert (3-class accuracy).", {})]], size=16)
    key(s, 6.55, "Data:", "all terms computed from the CSV tracks (highD), not from video: much faster.")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    s_title(prs)
    for n, fn in enumerate([s_overview, s_rewards, s_germany, s_formulations, s_happy, s_knobs, s_cues], 2):
        fn(prs, n)
    prs.save(OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
