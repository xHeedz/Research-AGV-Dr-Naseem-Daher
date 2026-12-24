"""
Deck for Dr. Daher's 11 Nov comments: US to Germany on real data, and one agent with tunable reward knobs.

    python scripts/build_us_de_deck.py
writes ../11-11-2026/US to Germany and Reward Knobs.pptx and ../11-11-2026/Speaker Notes - US to Germany.html (+ .pdf)
"""
import html
import os
import subprocess
import sys
import tempfile
import zipfile

import pandas as pd
from pptx import Presentation
from pptx.util import Inches

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_long_deck as B  # noqa: E402
from build_long_deck import (HEAD, INK, MAROON, MUTED, MX, NUM, SH, SW, TINT, WHITE, add_transition, arrow,  # noqa: E402
                             bullets, new, notes, rect, table, tb, title)
from paths import DATA_DIR, FIG_DIR  # noqa: E402

ROOT = os.path.abspath(os.path.join(DATA_DIR, "..", ".."))
OUT_DIR = os.path.join(ROOT, "11-11-2026")
OUT = os.path.join(OUT_DIR, "US to Germany and Reward Knobs.pptx")
FIG = lambda n: os.path.join(FIG_DIR, n)  # noqa: E731
NOTES = []
U = pd.read_csv(os.path.join(DATA_DIR, "us_to_german.csv"))
K = pd.read_csv(os.path.join(DATA_DIR, "knob_agent.csv"))


def auc(feat, fit, col="highD"):
    return float(U[(U["features"] == feat) & (U["fit"] == fit)][col].iloc[0])


def kn(part, agent, test, **knobs):
    r = K[(K["part"] == part) & (K["agent"] == agent) & (K["test"] == test)]
    for k, v in knobs.items():
        r = r[abs(r[f"knob_{k}"] - v) < 1e-9]
    return r.iloc[0]


def pct(x):
    return f"{100 * x:.1f}%"


def say(s, heading, text):
    notes(s, text)
    NOTES.append((heading, text))


def s_title(prs, crest, logo, n):
    s = new(prs, dark=True)
    s.shapes.add_picture(logo, Inches(MX), Inches(0.55), Inches(3.0))
    tb(s, MX, 2.35, 11, 0.4, "VIPP 301A  ·  DR. DAHER'S COMMENTS OF 11 NOVEMBER", size=13, color="E8C9CE", bold=True)
    tb(s, MX, 2.85, 12, 1.1, [[("US to Germany, and Reward Knobs", {"font": HEAD, "size": 44, "color": WHITE})]])
    tb(s, MX, 4.05, 12, 0.6, [[("what transfers  ·  speed order  ·  go with the flow  ·  one agent, tunable without retraining",
                                {"size": 18, "color": "E8C9CE"})]])
    tb(s, MX, 6.3, 8, 0.6, [[("Hadi Al Shmaissani", {"bold": True, "color": WHITE, "size": 16})],
                            [("Supervisor: Dr. Naseem Daher  ·  American University of Beirut", {"color": "E8C9CE", "size": 13})]])
    say(s, "Title", "Answers to the comments of the last meeting, US to Germany only (Lebanon later). Two parts: what happens "
        "when a model learned on American driving is used on German roads, including the speed order, going with the flow "
        "and the autobahn context; and the tuning knobs: one agent whose reward settings and formula weights are inputs, so "
        "they can be changed without retraining.")
    return s


def s_points(prs, crest, logo, n):
    s = new(prs)
    title(s, "Comments", "What was asked, and what was tested", n, crest)
    rows = [["comment", "what was tested", "slide"],
            ["order of the speed (KAN direction)", "v, v², v³ in the same model, US → Germany", "4"],
            ["autobahn: open speed, go with the flow", "speed against the traffic and the limit", "4, 5"],
            ["queues, fast lane: own weights for speed and wobble", "queue and fast lane terms, speed × fast lane, wobble × fast lane", "5"],
            ["generalizable", "fit on US, test on held out German recordings", "3, 4"],
            ["tuning knobs through the reward, not full retraining", "one agent with the knobs as inputs, against retrained agents", "6, 7"],
            ["rain", "not yet: the German data has no rain; next on the simulated autobahn", "8"],
            ["csv instead of video, ray casting", "already csv (drone tracks); ray casting for the simulator later", "8"]]
    table(s, MX, 1.6, SW - 2 * MX, 5.1, rows, col_w=[4.3, 6.7, SW - 2 * MX - 11.0], size=13.5, left_cols={0, 1})
    say(s, "What was asked", "Each comment from the last meeting, what was done for it, and the slide that shows it. Rain and "
        "ray casting are not done yet; they are on the last slide.")
    return s


def s_gap(prs, crest, logo, n):
    s = new(prs)
    title(s, "US → Germany", "The test, and the gap between the two countries", n, crest)
    s.shapes.add_picture(FIG("pres_usde_speeds.png"), Inches(MX), Inches(1.45), width=Inches(8.6))
    rect(s, 9.5, 1.55, 3.25, 4.9, TINT)
    tb(s, 9.7, 1.7, 2.9, 0.4, "the test", size=14, color=MAROON, bold=True)
    bullets(s, 9.7, 2.15, 2.95, ["no driver labels in either country", "first half of a car's track →",
                                 "does it break a rule in the second half?", "rule: headway < 0.9 s or ≥ 20% over the limit",
                                 "fit on US, test on held out German recordings"], size=12, step=0.78)
    tb(s, MX, 5.0, 8.6, 1.6, [[("US real: 2,712 cars (NGSIM US-101, I-80), all in traffic under 60 km/h", {"size": 13, "color": INK})],
                             [("Germany: 107,583 cars (highD) + 66,499 (exiD); 76% faster than any US car", {"size": 13, "color": INK})],
                             [("US-style SUMO roads (free flow and jams, calibrated on US-101): 7,950 cars", {"size": 13, "color": INK})]])
    say(s, "The test and the gap", "Neither the American nor the German drone data has driver labels, so the test is a "
        "prediction: from the first half of a car's track, will it break a rule in the second half (following closer than "
        "0.9 s, or 20% or more over the limit)? The models are fitted on American cars and tested on German recordings they "
        "never saw. The chart is the problem in one picture: the two American recordings are traffic jams (median 31 km/h), "
        "the German autobahn runs at 109 km/h, and three quarters of the German cars are faster than any American car. Our "
        "SUMO roads calibrated on US-101 fill the gap with free flow traffic, so they are tested as a second American source.")
    return s


def s_auc(prs, crest, logo, n):
    s = new(prs)
    title(s, "US → Germany", "Speed order and flow depend on the training data", n, crest)
    s.shapes.add_picture(FIG("pres_usde_auc.png"), Inches(MX), Inches(1.45), width=Inches(8.9))
    f1, f2, fd = "US real (NGSIM) -> DE", "US real + SUMO US-style -> DE", "DE -> DE (highD)"
    cards = [(f"{auc('speed cubed (v³)', f1):.2f} → {auc('speed cubed (v³)', f2):.2f}", "v³ trained on US jams only →\nwith free flow added"),
             (f"{auc('reference terms (v)', f1):.2f}", "plain v, US only\n(Germany's own fit " f"{auc('reference terms (v)', fd):.2f})"),
             (f"{auc('speed + flow + context', f2):.2f}", "v + flow + context,\nUS real + SUMO")]
    for i, (big, sub) in enumerate(cards):
        y = 1.55 + i * 1.7
        rect(s, 9.75, y, 3.0, 1.45, MAROON if i == 0 else TINT)
        tb(s, 9.95, y + 0.12, 2.7, 0.6, [[(big, {**NUM, "size": 24, "color": WHITE if i == 0 else MAROON})]])
        tb(s, 9.95, y + 0.72, 2.7, 0.7, sub, size=11.5, color="E8C9CE" if i == 0 else INK)
    tb(s, MX, 6.6, 12.2, 0.5, "curved and context terms need training data that covers the new roads; with it, they transfer",
       size=13, color=MAROON, bold=True)
    say(s, "Results", "AUC on the German test cars (1 perfect, 0.5 guessing). Blue: fitted on the American recordings only. "
        f"Plain speed transfers almost perfectly ({auc('reference terms (v)', f1):.3f} against {auc('reference terms (v)', fd):.3f} "
        f"when fitted on German data). Every curved or context term breaks: v³ {auc('speed cubed (v³)', f1):.2f}, flow and "
        f"context about 0.74. Reason: the American cars never drive fast, so a German car at 130 km/h is far outside "
        "anything seen; v³ puts a typical German car 13 American standard deviations away and the speed term swamps the "
        "score. Gold: adding the US-style SUMO roads, which include free flow, repairs it: v³ "
        f"{auc('speed cubed (v³)', f2):.2f}, v + flow + context {auc('speed + flow + context', f2):.2f}. Grey: fitted on German "
        "data, every version reaches 0.93 to 0.94. So for this rule test the order of the speed matters little once the "
        "data covers the speeds; the linear term is the safest when it does not. The KAN shapes came from UAH drivers, whose "
        "speeds cover the range.")
    return s


def s_weights(prs, crest, logo, n):
    s = new(prs)
    title(s, "Autobahn", "What German data says about the autobahn terms", n, crest)
    s.shapes.add_picture(FIG("pres_usde_weights.png"), Inches(MX), Inches(1.45), width=Inches(9.0))
    tb(s, 9.85, 1.55, 2.9, 0.4, "on German roads", size=14, color=MAROON, bold=True)
    bullets(s, 9.85, 2.0, 2.9, ["gap matters most", "then speed, over the limit, faster than traffic",
                               "in a queue: less risk", "fast lane: little extra weight for speed or wobble"], size=12.5, step=0.85)
    tb(s, MX, 5.0, 9.0, 1.4, [[("US jams only: no weight on 'over the limit', 'faster than traffic', 'queue' (never seen)",
                                {"size": 13, "color": INK})],
                              [("with free flow added: the same signs as Germany", {"size": 13, "color": INK, "bold": True})]])
    say(s, "Autobahn terms", "Weights of the model with all terms (standardized, so they compare). Maroon: fitted on German "
        "data. The gap to the car ahead dominates, then speed, being over the limit and being faster than the traffic around "
        "(go with the flow); being in a queue lowers the risk. The fast lane adds little: the separate weights for speed and "
        "wobble in the fast lane are close to zero, so for this rule test the fast lane is not a special case. Blue: the "
        "American jams cannot teach 'over the limit', 'faster than traffic' or 'queue' because every car is in a queue and "
        "nobody speeds; their weights are about zero. Gold: with the free flow SUMO roads added, the weights take the same "
        "signs as the German ones. Caveat: the test is about breaking a rule, which is close to but not the same as "
        "aggressiveness.")
    return s


def s_knob_idea(prs, crest, logo, n):
    s = new(prs)
    title(s, "Reward knobs", "One agent, tunable without retraining", n, crest)
    boxes = [("knobs", "wait cost · danger factor ·\nmiss penalty · speed weight ·\nlane wobble weight"),
             ("training", "a new random setting\nevery episode;\nthe agent sees it"),
             ("use", "turn a knob,\nsame agent,\nno retraining")]
    for i, (h, sub) in enumerate(boxes):
        x = MX + i * 4.2
        rect(s, x, 1.6, 3.6, 1.55, MAROON if i == 2 else TINT)
        tb(s, x + 0.2, 1.72, 3.2, 0.4, h, size=15, color=WHITE if i == 2 else MAROON, bold=True)
        tb(s, x + 0.2, 2.12, 3.2, 1.0, sub, size=12.5, color=WHITE if i == 2 else INK)
        if i < 2:
            arrow(s, x + 3.65, 2.37, x + 4.15, 2.37)
    d0, c0, c1 = (kn("1 default", a, "autobahn") for a in ("fixed default", "conditioned seed 0", "conditioned seed 1"))
    o0, oc0, oc1 = (kn("1 default", a, "other roads") for a in ("fixed default", "conditioned seed 0", "conditioned seed 1"))
    w8, w80, w81 = (kn("2 retrain check", a, "autobahn", wait_cost=0.008) for a in ("fixed wait 0.008", "conditioned seed 0", "conditioned seed 1"))
    m4, m40, m41 = (kn("2 retrain check", a, "autobahn", miss=4.0) for a in ("fixed miss 4", "conditioned seed 0", "conditioned seed 1"))
    rows = [["setting", "agent", "autobahn", "other roads", "seconds (autobahn)"],
            ["default", "retrained for it", pct(d0["balanced_acc"]), pct(o0["balanced_acc"]), f"{d0['seconds']:.1f}"],
            ["default", "knob agent (2 seeds)", f"{pct(c0['balanced_acc'])} / {pct(c1['balanced_acc'])}",
             f"{pct(oc0['balanced_acc'])} / {pct(oc1['balanced_acc'])}", f"{c0['seconds']:.1f} / {c1['seconds']:.1f}"],
            ["wait cost × 4", "retrained for it", pct(w8["balanced_acc"]), "", f"{w8['seconds']:.1f}"],
            ["wait cost × 4", "knob agent, turned", f"{pct(w80['balanced_acc'])} / {pct(w81['balanced_acc'])}", "",
             f"{w80['seconds']:.1f} / {w81['seconds']:.1f}"],
            ["miss penalty × 2", "retrained for it", pct(m4["balanced_acc"]), "", f"{m4['seconds']:.1f}"],
            ["miss penalty × 2", "knob agent, turned", f"{pct(m40['balanced_acc'])} / {pct(m41['balanced_acc'])}", "",
             f"{m40['seconds']:.1f} / {m41['seconds']:.1f}"]]
    table(s, MX, 3.45, SW - 2 * MX, 3.2, rows, col_w=[2.3, 3.0, 2.6, 2.6, SW - 2 * MX - 10.5], size=12.5,
          cell_fill=lambda r, c: TINT if r in (2, 4, 6) and c > 0 else None)
    tb(s, MX, 6.8, 12.2, 0.4, "trained on US-style SUMO roads only; tested on the simulated autobahn (true labels), seeds 7 to 9; "
       "one agent for all settings costs 2 to 3 points at the default",
       size=12, color=MUTED)
    say(s, "One agent with knobs", "Dr. Daher's point: tune the agent through the reward instead of retraining it. The knob "
        "agent sees five settings as extra inputs: the cost of waiting, how much danger raises that cost, the penalty for "
        "missing an aggressive driver, and multipliers on the formula weights of speed and lane wobble. During training each "
        "episode gets a random setting, so it learns how to behave under all of them. Table: at the default setting the knob "
        f"agent reaches {pct(c0['balanced_acc'])} and {pct(c1['balanced_acc'])} on the autobahn against {pct(d0['balanced_acc'])} "
        "for the agent trained for that one setting. Turned to a wait cost four times higher or a miss penalty twice as high, "
        "it is compared with agents retrained for exactly those settings: wait cost x4, knob agent {pct(w80['balanced_acc'])} "
        f"and {pct(w81['balanced_acc'])} against {pct(w8['balanced_acc'])} retrained; miss penalty x2, {pct(m40['balanced_acc'])} "
        f"and {pct(m41['balanced_acc'])} against {pct(m4['balanced_acc'])}. Honest reading: one agent for every setting costs "
        "2 to 3 points against an agent trained for one setting, and it decides sooner at the same knob values (about 23 s "
        "against 35 s), so the same knob value does not mean the same behaviour as in a retrained agent; the next slide "
        "compares them at equal decision time. All were trained on the US-style roads only and tested on the simulated "
        "autobahn.")
    return s


def s_knob_sweeps(prs, crest, logo, n):
    s = new(prs)
    title(s, "Reward knobs", "Turning the knobs on the autobahn, no retraining", n, crest)
    s.shapes.add_picture(FIG("pres_knob_sweeps.png"), Inches(MX), Inches(1.45), width=Inches(12.1))
    t = K[K["part"] == "4 tuned on autobahn seeds 0 to 6"]
    ta = t[t["test"] == "autobahn"]
    to = t[t["test"] == "other roads"]
    d0 = kn("1 default", "conditioned seed 0", "autobahn")
    d1 = kn("1 default", "conditioned seed 1", "autobahn")
    sx, lx = ta["knob_speed_x"].iloc[0], ta["knob_lane_x"].iloc[0]
    tb(s, MX, 5.55, 12.2, 1.2, [[(f"tuned for the autobahn on seeds 0 to 6 (speed weight × {sx:g}, wobble weight × {lx:g}), tested on "
                                  f"seeds 7 to 9: {pct(ta['balanced_acc'].iloc[0])} / {pct(ta['balanced_acc'].iloc[1])} "
                                  f"(default {pct(d0['balanced_acc'])} / {pct(d1['balanced_acc'])})", {"size": 14, "color": INK, "bold": True})],
                                [(f"same setting back on the other roads: {pct(to['balanced_acc'].iloc[0])} / {pct(to['balanced_acc'].iloc[1])}",
                                  {"size": 13, "color": INK})]])
    tb(s, MX, 6.6, 12.2, 0.5, "the wait cost is the knob that matters: at 0.0005 the knob agent matches the retrained agent "
       "(81.2% vs 80.8%), 3 s sooner", size=13, color=MAROON, bold=True)
    say(s, "Knob sweeps", "One knob at a time on the autobahn test, same agent, nothing retrained. Left: the wait cost sets "
        "when the agent decides. Middle: the miss penalty trades caught aggressive drivers against false alarms on normal "
        "ones. Right: the formula weight multipliers for speed and lane wobble, Dr. Daher's autobahn knobs. Bottom line: the "
        "two weight knobs were tuned on autobahn seeds 0 to 6 (a 5 by 5 grid, only evaluations, no training) and the best "
        "setting tested on seeds 7 to 9, then checked back on the other roads. Numbers: the wait cost is the knob that "
        "matters. Turned from 0.008 to 0.0005 the agent goes from deciding after 15 s at 75.5% to 32 s at 81.2%; at 0.0005 it "
        "matches the agent retrained at the default (80.8% after 35 s), sooner. The miss penalty and the danger factor change "
        "little on the autobahn (only one car there reaches high danger, so the danger effect cannot be seen). The weight "
        "knobs move accuracy by about 2 points: a smaller lane wobble weight helps on the autobahn, as Dr. Daher expected "
        "(lane changes there are normal, not aggressive). Tuned, the gain is about 1 point, and the same setting also helps "
        "on the other roads.")
    return s


def s_next(prs, crest, logo, n):
    s = new(prs)
    title(s, "Next", "Toward 9 to 10 December", n, crest)
    rows = [["step", "why"],
            ["knob agent on real German tracks (rule test)", "the paper's generalization claim on real data"],
            ["rain on the simulated autobahn", "Dr. Daher's condition; a knob or context input, tested without retraining"],
            ["free flow real US data (NGSIM has jams only)", "check the SUMO fix on real driving"],
            ["reward knobs: DriveSafe style terms (over 15%, under 0.5 s)", "theirs vs ours vs a middle, as knobs"],
            ["ray casting sensors in SUMO instead of exact positions", "what a car's own sensors would see, fast"]]
    table(s, MX, 1.6, SW - 2 * MX, 4.2, rows, col_w=[5.6, SW - 2 * MX - 5.6], size=14, left_cols={0, 1})
    say(s, "Next steps", "The remaining comments and the steps toward the paper deadline: run the knob agent on real German "
        "tracks; add rain to the simulated autobahn and see whether a knob handles it without retraining; find free flow "
        "real American data to confirm the SUMO fix; add DriveSafe's threshold terms as knobs, which answers 'theirs, mine or "
        "a middle'; and use ray casting sensors in the simulator instead of exact positions.")
    return s


SLIDE_FNS = [s_title, s_points, s_gap, s_auc, s_weights, s_knob_idea, s_knob_sweeps, s_next]


def notes_pdf():
    body = "".join(f"<div class='slide'><div class='n'>SLIDE {i + 1}</div><h2>{html.escape(h)}</h2>"
                   f"<div class='say'>{html.escape(t)}</div></div>" for i, (h, t) in enumerate(NOTES))
    css = ("body{font-family:Helvetica,Arial,sans-serif;font-size:11.5pt;line-height:1.45;color:#231a1c;max-width:720px;"
           "margin:28px auto}h1{font-size:18pt;color:#7a1f2b}.slide{border-top:1px solid #e9e2e3;padding:10px 0 6px;"
           "page-break-inside:avoid}.n{color:#7a1f2b;font-weight:bold;font-size:10pt}h2{font-size:13.5pt;margin:2px 0 4px}"
           ".say{background:#fbf3f4;border-left:3px solid #7a1f2b;padding:6px 10px}")
    page = os.path.join(OUT_DIR, "Speaker Notes - US to Germany.html")
    open(page, "w").write(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"
                          f"<h1>Speaker notes: US to Germany, and Reward Knobs</h1>{body}</body></html>")
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(chrome):
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.join(OUT_DIR, 'Speaker Notes - US to Germany.pdf')}", page],
                       capture_output=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    B.TOTAL[0] = len(SLIDE_FNS)
    prs = Presentation(B.SRC)
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    with zipfile.ZipFile(B.SRC) as z:
        tmp = tempfile.mkdtemp()
        crest, logo = os.path.join(tmp, "crest.png"), os.path.join(tmp, "logo.png")
        open(crest, "wb").write(z.read("ppt/media/image-2-1.png"))
        open(logo, "wb").write(z.read("ppt/media/image-1-1.png"))
    ids = prs.slides._sldIdLst
    for sid in list(ids):
        prs.part.drop_rel(sid.rId)
        ids.remove(sid)
    for i, fn in enumerate(SLIDE_FNS):
        add_transition(fn(prs, crest, logo, i + 1))
    prs.save(OUT)
    notes_pdf()
    print("written", OUT)


if __name__ == "__main__":
    main()
