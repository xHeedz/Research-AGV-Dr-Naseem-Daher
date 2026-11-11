"""
Short deck for the 11 Nov meeting with Dr. Daher: the reward, explained term by term with the results already in
hand, and generalization from the US calibrated simulator to Germany to a simulated Beirut.

    python scripts/build_nov11_deck.py
writes ../11-11-2026/Reward and Generalization.pptx and ../11-11-2026/Speaker Notes.html (+ .pdf with Chrome)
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
OUT = os.path.join(OUT_DIR, "Reward and Generalization.pptx")
FIG = lambda n: os.path.join(FIG_DIR, n)  # noqa: E731
NOTES = []
T = pd.read_csv(os.path.join(DATA_DIR, "beirut_transfer.csv"))
C = pd.read_csv(os.path.join(DATA_DIR, "beirut_cutoffs.csv")).set_index("world")
AG = T[T["kind"] == "agent"].set_index("agent")
FO = T[T["kind"] == "formula"].set_index(["world", "formula"])
BEI = "Beirut (SUMO)"


def ag(key, col="balanced_acc"):
    return float(AG[AG.index.str.contains(key, regex=False)][col].iloc[0])


def pct(x):
    return f"{100 * x:.0f}%"


def say(s, heading, text):
    notes(s, text)
    NOTES.append((heading, text))


def s_title(prs, crest, logo, n):
    s = new(prs, dark=True)
    s.shapes.add_picture(logo, Inches(MX), Inches(0.55), Inches(3.0))
    tb(s, MX, 2.35, 11, 0.4, "VIPP 301A  ·  MEETING 11 NOVEMBER 2026", size=13, color="E8C9CE", bold=True)
    tb(s, MX, 2.85, 12, 1.1, [[("Reward and Generalization", {"font": HEAD, "size": 44, "color": WHITE})]])
    tb(s, MX, 4.05, 12, 0.6, [[("what the reward asks for  ·  US → Germany → Beirut", {"size": 18, "color": "E8C9CE"})]])
    tb(s, MX, 6.3, 8, 0.6, [[("Hadi Al Shmaissani", {"bold": True, "color": WHITE, "size": 16})],
                            [("Supervisor: Dr. Naseem Daher  ·  American University of Beirut", {"color": "E8C9CE", "size": 13})]])
    say(s, "Title", "Two topics from the last meeting. First, the reward of the labelling agent: every term, what it asks the "
        "agent to do, and what changing it did in the runs already made (new reward experiments come next week). Second, "
        "generalization: the model was built on a simulator calibrated to US traffic and on real Spanish drivers (UAH); "
        "how it holds on German roads, and on a simulated Beirut.")
    return s


def s_reward(prs, crest, logo, n):
    s = new(prs)
    title(s, "Reward", "The reward, term by term", n, crest)
    steps = [("watch 1 s", "−0.002 · (1 + 5 dₜ)"), ("watch 1 s", "−0.002 · (1 + 5 dₜ)"), ("…", ""),
             ("give a label", "+1 right  /  −1 wrong")]
    w, gap, y = 2.6, 0.45, 1.6
    for i, (head, val) in enumerate(steps):
        x = MX + i * (w + gap)
        rect(s, x, y, w, 1.25, MAROON if i == 3 else TINT)
        tb(s, x + 0.15, y + 0.15, w - 0.3, 0.4, head, size=15, color=WHITE if i == 3 else MAROON, bold=True)
        tb(s, x + 0.15, y + 0.62, w - 0.3, 0.5, [[(val, {**NUM, "size": 15, "color": WHITE if i == 3 else INK})]])
        if i < 3:
            arrow(s, x + w + 0.05, y + 0.62, x + w + gap - 0.05, y + 0.62)
    rows = [["term", "value", "asks the agent to"],
            ["right label", "+1", "be correct"],
            ["wrong label", "−1", "not guess"],
            ["each second watched", "−0.002 · (1 + 5 dₜ)", "not wait forever; decide faster when the car is in danger"],
            ["missed aggressive driver", "−(1 + 2 · max dₜ)  (instead of −1)", "never let a dangerous driver through"],
            ["no label after 60 s", "−1", "always decide"]]
    table(s, MX, 3.15, 8.1, 3.3, rows, col_w=[2.5, 2.6, 3.0], size=13, left_cols={2})
    rect(s, 9.0, 3.15, 3.75, 3.3, TINT)
    tb(s, 9.2, 3.3, 3.4, 0.4, "worked example", size=14, color=MAROON, bold=True)
    tb(s, 9.2, 3.75, 3.4, 2.6, [[("aggressive car, watched 10 s:", {"size": 12, "color": INK, "bold": True})],
                               [("8 s safe (d = 0): 8 × 0.002 = 0.016", {"size": 12, "color": INK})],
                               [("2 s close (d = 0.5): 2 × 0.002 × 3.5 = 0.014", {"size": 12, "color": INK})],
                               [("says aggressive: 1 − 0.030 = 0.97", {"size": 12, "color": INK, "bold": True})],
                               [("says normal: −(1 + 2 × 0.5) − 0.030 = −2.03", {"size": 12, "color": MAROON, "bold": True})]])
    tb(s, MX, 6.65, 12.2, 0.4, "dₜ = danger of second t = max[ (1 − TTC / 4 s)²,  (1 − headway / 1 s)² ],  0 when safe, 1 at contact",
       size=12, color=MUTED)
    say(s, "The reward, term by term",
        "The agent watches a car one second at a time. Each second it either keeps watching or gives a label. Watching "
        "costs a little (0.002 per second), and five times more per unit of danger: d is 0 when the car is safe and grows "
        "toward 1 when the time to collision drops under 4 s or the headway under 1 s. When it labels, it gets +1 if right "
        "and −1 if wrong; if the car was aggressive and it said otherwise, the penalty grows with how dangerous the car "
        "was, up to −3. If it never decides within 60 s, −1. Example on the right: 10 s of watching cost 0.03; the right "
        "label nets 0.97; calling this aggressive car normal costs about −2. So the agent learns: watch while it is cheap, "
        "decide fast when the car is in danger, and do not miss dangerous drivers.")
    return s


def s_reward_effects(prs, crest, logo, n):
    s = new(prs)
    title(s, "Reward", "What each term did when it was changed", n, crest)
    rows = [["term changed", "change", "accuracy", "decision time", "what it shows"],
            ["wait cost (UAH, earlier index)", "0.001 → 0.002 → 0.005 per s", "77.3 → 77.6 → 77.9%", "8.6 → 9.1 → 5.5 s",
             "price of waiting sets when it decides"],
            ["growing wait cost", "+0.0001 per second already watched", "71.0 → 69.3%", "29.0 → 30.0 s",
             "no gain: dropped"],
            ["wrong label cost", "conservative ↔ aggressive costs 2", "71.0 → 69.9%", "29.0 → 30.4 s", "no gain: dropped"],
            ["missed aggressive (UAH, earlier)", "−1 → −2", "aggressive caught 65 → 69%,\nnormal 90 → 79%", "9.1 → 17.1 s",
             "trades false alarms for catches"],
            ["wait 5 s action", "added", "71.0 → 72.2%", "29.0 → 32.7 s", "kept"],
            ["danger (risk reward)", "× (1 + 5 dₜ), miss up to −3", "79.5 → 79.7%",
             "35.1 → 31.4 s;\ndangerous flagged 22.3 → 19.3 s", "kept: same accuracy, faster on danger"]]
    table(s, MX, 1.6, SW - 2 * MX, 4.85, rows, col_w=[2.7, 2.9, 2.35, 2.15, SW - 2 * MX - 10.1], size=12.5,
          left_cols={1, 2, 3, 4}, cell_fill=lambda r, c: TINT if r == 6 and c > 0 else None)
    tb(s, MX, 6.6, 12.2, 0.5, "the reward changes when the agent decides, much more than how accurate it is; "
       "next week: new runs, one term at a time on the same data", size=13, color=MAROON, bold=True)
    say(s, "What each term did",
        "These are the runs already made; each row changed one part of the reward. Accuracy is balanced accuracy over the "
        "three classes on SUMO test drivers unless the row says UAH (the UAH rows are from September with the earlier "
        "index, so only the direction counts). Wait cost: cheaper waiting means the agent waits longer, dearer waiting "
        "means it decides earlier, with almost the same accuracy. A growing wait cost and a bigger cost for confusing "
        "conservative with aggressive did not help, so they were dropped. Doubling the cost of missing an aggressive "
        "driver catches more of them (65 to 69%) but flags more normal drivers (normal correct 90 to 79%) and waits twice "
        "as long. The wait 5 s action helped a little. The danger term (risk reward) keeps accuracy and makes the agent "
        "decide 4 s sooner overall and flag dangerous drivers 3 s sooner. The open question for the new runs: the numbers "
        "0.002, 5 and 2 were set by hand; next week each is varied on the same data and seeds.")
    return s


def s_germany(prs, crest, logo, n):
    s = new(prs)
    title(s, "Generalization", "Step 1: from the US calibrated simulator to Germany", n, crest)
    rect(s, MX, 1.55, 3.6, 4.95, TINT)
    tb(s, MX + 0.2, 1.7, 3.2, 0.4, "built on", size=14, color=MAROON, bold=True)
    tb(s, MX + 0.2, 2.15, 3.2, 1.6, [[("SUMO drivers, headways calibrated to US-101 traffic (NGSIM)", {"size": 13, "color": INK})],
                                    [("", {"size": 6})],
                                    [("real drivers from UAH (Spain)", {"size": 13, "color": INK})]])
    tb(s, MX + 0.2, 3.75, 3.2, 0.4, "German differences", size=14, color=MAROON, bold=True)
    tb(s, MX + 0.2, 4.2, 3.2, 2.2, [[("no speed limit on part of the autobahn", {"size": 13, "color": INK})],
                                   [("strict keep right, no overtaking on the right", {"size": 13, "color": INK})],
                                   [("15% trucks at 80 km/h", {"size": 13, "color": INK})]])
    tb(s, 4.55, 1.55, 8.2, 0.4, "simulated autobahn (true labels), agent accuracy", size=14, color=MAROON, bold=True)
    rows = [["agent", "trained on", "accuracy"],
            ["plain inputs", "US-style roads only", "72.9%"],
            ["relative inputs (speed vs limit, vs traffic)", "US-style roads only", "80.7%"],
            ["relative + 'Germany' flag", "US-style + autobahn", "73.8%"],
            ["relative", "autobahn only", "70.8%"]]
    table(s, 4.55, 1.95, 8.2, 2.05, rows, col_w=[4.0, 2.6, 1.6], size=12.5, left_cols={0, 1},
          cell_fill=lambda r, c: TINT if r == 2 else None)
    tb(s, 4.55, 4.25, 8.2, 0.4, "real German data (no labels): predict who breaks a rule later, AUC", size=14, color=MAROON,
       bold=True)
    rows = [["", "highD", "exiD", "inD", "rounD", "uniD"],
            ["formula (no retraining)", "0.92", "0.87", "0.94", "0.80", "0.96"],
            ["agent, simulator only", "0.89", "0.85", "0.88", "0.79", "0.95"],
            ["agent, signals + FSM", "0.90", "0.86", "0.80", "0.64", "0.86"]]
    table(s, 4.55, 4.65, 8.2, 1.85, rows, col_w=[3.2, 1.0, 1.0, 1.0, 1.0, 1.0], size=12.5)
    tb(s, MX, 6.7, 12.2, 0.4, "relative inputs transfer; the formula's ranking holds on real German roads", size=13,
       color=MAROON, bold=True)
    say(s, "From the US calibrated simulator to Germany",
        "What the model was built on: SUMO drivers whose following distances were calibrated to US-101 traffic, and real "
        "drivers from the UAH data set, which is Spanish. Germany differs: part of the autobahn has no speed limit, keep "
        "right is strict, and there are many trucks. Top table, simulated autobahn with true labels, three seeds: the agent "
        "with plain inputs gets 72.9%; with relative inputs (speed compared with the limit and with the traffic around) it "
        "gets 80.7% without ever seeing the autobahn. Adding a 'Germany' flag or training on the autobahn alone was worse. "
        "Bottom table, real German drone data, which has no driver labels: the test is to predict from the first half of a "
        "track whether the car breaks a rule (headway under 0.9 s or 20% over the limit) in the second half. The plain "
        "formula, with no retraining, ranks drivers well on all five data sets (0.80 to 0.96). The agents trained on the "
        "simulator hold on the motorways but drop on the urban sets (inD, rounD), where almost nobody breaks the rule.")
    return s


def s_beirut_setup(prs, crest, logo, n):
    s = new(prs)
    title(s, "Generalization", "Step 2: a simulated Beirut", n, crest)
    rect(s, MX, 1.55, 3.7, 5.0, TINT)
    tb(s, MX + 0.2, 1.7, 3.3, 0.4, "Beirut in SUMO", size=14, color=MAROON, bold=True)
    lines = ["4 × 4 grid of 150 m blocks, 2 lanes, 50 km/h", "no traffic lights", "dense: 2,400 cars / hour",
             "drivers: 10% calm, 45% normal, 45% aggressive", "everyone: tighter gaps (1.5 m), loose lanes, pushy lane changes",
             "10 seeds, 4,500 cars"]
    bullets(s, MX + 0.2, 2.2, 3.35, lines, size=12.5, step=0.68)
    s.shapes.add_picture(FIG("pres_beirut_ranking.png"), Inches(4.55), Inches(1.5), width=Inches(8.2))
    nf, na = C.loc[BEI, "flagged_normal"], C.loc[BEI, "flagged_aggressive"]
    tb(s, 4.55, 4.85, 8.2, 1.6, [[(f"ranking: aggressive above normal in {FO.loc[(BEI, 'reference'), 'auc_A_vs_N']:.0%} of "
                                   f"pairs (extended {FO.loc[(BEI, 'extended'), 'auc_A_vs_N']:.0%})",
                                   {"size": 14, "color": INK})],
                                 [(f"cut-off 27.5: flags {pct(nf)} of normal and only {pct(na)} of aggressive drivers",
                                   {"size": 14, "color": INK})],
                                 [(f"Beirut moves at {C.loc[BEI, 'median_speed_kmh']:.0f} km/h (US-style roads "
                                   f"{C.loc['other roads (SUMO, US calibrated)', 'median_speed_kmh']:.0f}): every score drops",
                                   {"size": 14, "color": INK})]])
    tb(s, MX, 6.75, 12.2, 0.4, "simulated, not real Lebanese data: a stress test of what transfers", size=12, color=MUTED)
    say(s, "A simulated Beirut",
        "There are no Lebanese recordings yet, so a Beirut style city centre was built in SUMO: a grid of short blocks, two "
        "lanes, 50 km/h, junctions without traffic lights, dense traffic, and a driver mix leaning aggressive. Every driver "
        "keeps tighter gaps, holds the lane loosely and changes lanes more pushily. The three driver types themselves are "
        "the same as everywhere else, so 'aggressive' means the same thing. Left chart: the formula, with the same weights "
        "and no refit, still puts aggressive drivers above normal ones (AUC "
        f"{FO.loc[(BEI, 'reference'), 'auc_A_vs_N']:.2f}, extended {FO.loc[(BEI, 'extended'), 'auc_A_vs_N']:.2f}); the "
        "extended formula gains because speed relative to the traffic matters in a jam. Right chart: but every score is "
        "much lower, because the city is slow (median "
        f"{C.loc[BEI, 'median_speed_kmh']:.0f} km/h). Median aggressive score {C.loc[BEI, 'median_score_aggressive']:.1f}, "
        f"far below the cut-off 27.5, so the fixed cut-off flags only {pct(na)} of aggressive drivers. Normal vs "
        f"conservative separates less well ({FO.loc[(BEI, 'reference'), 'auc_N_vs_C']:.2f}).")
    return s


def s_beirut_labels(prs, crest, logo, n):
    s = new(prs)
    title(s, "Generalization", "Beirut labels, and what moving to Lebanon needs", n, crest)
    s.shapes.add_picture(FIG("pres_beirut_accuracy.png"), Inches(MX), Inches(1.45), width=Inches(8.0))
    tb(s, 8.95, 1.5, 3.8, 0.4, "what travels", size=14, color=MAROON, bold=True)
    bullets(s, 8.95, 1.95, 3.8, ["the ranking (Germany real, Beirut simulated)", "relative inputs (speed vs limit, vs traffic)"],
            size=12.5, step=0.6)
    tb(s, 8.95, 3.25, 3.8, 0.4, "what does not", size=14, color=MAROON, bold=True)
    bullets(s, 8.95, 3.7, 3.8, ["fixed cut-offs", "agents trained elsewhere"], size=12.5, step=0.5)
    tb(s, 8.95, 4.85, 3.8, 0.4, "for real Lebanon", size=14, color=MAROON, bold=True)
    bullets(s, 8.95, 5.3, 3.8, ["record Beirut drivers (phone app)", "cut-offs from local normal drivers",
                                "train the agent on local data"], size=12.5, step=0.5)
    say(s, "Beirut labels",
        "Chart: balanced accuracy over the three classes on the Beirut test drivers (guessing is 33%). The formula with the "
        f"fixed cut-offs gets {pct(C.loc[BEI, 'balanced_fixed_cutoffs'])}, because the cut-offs were set for faster roads. "
        f"The same formula with local cut-offs ({C.loc[BEI, 'local_cutoffs']}, fitted on Beirut seeds 0 to 6) gets "
        f"{pct(C.loc[BEI, 'balanced_local_cutoffs'])}. Agents that never saw Beirut: plain inputs {pct(ag('A_naive'))}, "
        f"relative inputs {pct(ag('B_relative'))}. With some Beirut training: {pct(ag('B + Beirut'))} when added to the "
        f"other roads, {pct(ag('Beirut only'))} on Beirut alone. The agents that never saw Beirut mostly fail on normal "
        f"drivers (normal correct {pct(ag('A_naive', 'acc_normal'))} and {pct(ag('B_relative', 'acc_normal'))}): slow city "
        "driving looks calm to them. Mixing Beirut into the old training data helps less than training on Beirut alone, "
        "because the old roads dominate. Caution: the Beirut types differ a lot (aggressive drivers follow at about 9 m, "
        "normal ones at about 27 m), so 91% is an easy simulated case, not a promise for real data. So: the ranking "
        "travels, the labels need local calibration, and local training data matters most. For real Lebanon: record Beirut drivers the way UAH "
        "did (a phone app), set the cut-offs from local normal drivers, and retrain with that data; this simulator gives "
        "the place to test it before the recordings exist.")
    return s


SLIDE_FNS = [s_title, s_reward, s_reward_effects, s_germany, s_beirut_setup, s_beirut_labels]


def notes_pdf():
    body = "".join(f"<div class='slide'><div class='n'>SLIDE {i + 1}</div><h2>{html.escape(h)}</h2>"
                   f"<div class='say'>{html.escape(t)}</div></div>" for i, (h, t) in enumerate(NOTES))
    css = ("body{font-family:Helvetica,Arial,sans-serif;font-size:11.5pt;line-height:1.45;color:#231a1c;max-width:720px;"
           "margin:28px auto}h1{font-size:18pt;color:#7a1f2b}.slide{border-top:1px solid #e9e2e3;padding:10px 0 6px;"
           "page-break-inside:avoid}.n{color:#7a1f2b;font-weight:bold;font-size:10pt}h2{font-size:13.5pt;margin:2px 0 4px}"
           ".say{background:#fbf3f4;border-left:3px solid #7a1f2b;padding:6px 10px}")
    page = os.path.join(OUT_DIR, "Speaker Notes.html")
    open(page, "w").write(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"
                          f"<h1>Speaker notes: Reward and Generalization</h1>{body}</body></html>")
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(chrome):
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.join(OUT_DIR, 'Speaker Notes.pdf')}", page], capture_output=True)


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
