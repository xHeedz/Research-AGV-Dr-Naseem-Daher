"""
Weekly update for Dr. Daher (15 Nov 2026), 8 simple slides: semester overview, current rewards, the model on Germany as
it is, DriveSafe vs mine vs a middle, engineering the terms (KAN), the knobs, conditions and cues.

    python scripts/build_weekly_nov15.py
writes ../15-11-2026/Weekly Update.pptx
"""
import os
import sys
import tempfile
import zipfile

import pandas as pd
from pptx import Presentation
from pptx.util import Inches

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_long_deck as B  # noqa: E402
from build_long_deck import HEAD, INK, MAROON, MX, SH, SW, TINT, WHITE, add_transition, new, notes, table, tb, title  # noqa: E402
from paths import DATA_DIR  # noqa: E402

OUT_DIR = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "15-11-2026"))
OUT = os.path.join(OUT_DIR, "Weekly Update.pptx")
HM = pd.read_csv(os.path.join(DATA_DIR, "happy_medium.csv"), index_col=0)["auc"]


def take(s, text):
    tb(s, MX, 6.55, SW - 2 * MX, 0.5, text, size=16, color=MAROON, bold=True)


def s_title(prs, crest, logo, n):
    s = new(prs, dark=True)
    s.shapes.add_picture(logo, Inches(MX), Inches(0.55), Inches(3.0))
    tb(s, MX, 2.4, 11, 0.4, "VIPP 301A  ·  WEEKLY UPDATE  ·  15 NOVEMBER 2026", size=13, color="E8C9CE", bold=True)
    tb(s, MX, 2.9, 12, 1.1, [[("Reward, Knobs and Germany", {"font": HEAD, "size": 44, "color": WHITE})]])
    tb(s, MX, 6.3, 8, 0.6, [[("Hadi Al Shmaissani", {"bold": True, "color": WHITE, "size": 16})],
                            [("Supervisor: Dr. Naseem Daher", {"color": "E8C9CE", "size": 13})]])
    notes(s, "Weekly update: where the project stands, the reward, the model on Germany, DriveSafe vs mine, the knobs, and "
             "the conditions and cues to add. A paper draft is attached separately.")
    return s


def s_overview(prs, crest, logo, n):
    s = new(prs)
    title(s, "Semester", "What I built this semester", n, crest)
    rows = [["#", "added", "result"],
            ["1", "data: UAH (real, labelled by DriveSafe), NGSIM (US), SUMO drivers with true labels", "one clean format"],
            ["2", "one formula: AI = 100 · (0.25 v + 0.35 a² + 0.30 g + 0.10 ℓ)", "UAH 0.89"],
            ["3", "new signals: time to collision, speed vs limit, speed vs traffic, IDM (physics)", "UAH 0.91"],
            ["4", "KAN: learns the shape of each term", "speed v³, accel straight"],
            ["5", "PPO agent: watch or label, risk reward, experts per road (FSM)", "SUMO 80%"],
            ["6", "Gaussian agent (score + confidence), inverse RL", "rank 0.88"],
            ["7", "DriveSafe compared, reward knobs, German roads", "this update"]]
    table(s, MX, 1.6, SW - 2 * MX, 4.7, rows, col_w=[0.6, 8.9, SW - 2 * MX - 9.5], size=15, left_cols={1, 2})
    take(s, "now: one model that scores drivers and should transfer between countries")
    notes(s, "UAH and SUMO numbers are AUC (chance an aggressive driver scores above a normal one) on held out drivers; "
             "80% is the agent's balanced accuracy on SUMO test drivers.")
    return s


def s_rewards(prs, crest, logo, n):
    s = new(prs)
    title(s, "Reward", "The reward of each model I tested", n, crest)
    rows = [["model", "reward"],
            ["PPO labelling agent (first)", "+1 right · −1 wrong · −0.002 per second waited"],
            ["PPO + risk (current)", "−0.002 · (1 + 5 d) per second waited · missed aggressive: −(1 + 2 · max d)"],
            ["Gaussian agent", "log of N(true z; μ, σ²), floored at −10, divided by 10"],
            ["Inverse RL", "learned from the drivers' own choices: r = θ · features"],
            ["Knob agent (new)", "risk reward, with wait cost, danger factor and miss penalty as inputs"]]
    table(s, MX, 1.6, SW - 2 * MX, 3.9, rows, col_w=[3.6, SW - 2 * MX - 3.6], size=16, left_cols={0, 1})
    tb(s, MX, 5.75, SW - 2 * MX, 0.5, "d = danger of a second = max[(1 − TTC/4 s)², (1 − headway/1 s)²]: 0 safe, 1 contact",
       size=14, color=INK)
    take(s, "current: PPO + risk reward")
    notes(s, "Right label +1, wrong −1. Waiting costs a little, more when the car is in danger. Missing an aggressive driver "
             "costs up to 3 if it was dangerous.")
    return s


def s_germany(prs, crest, logo, n):
    s = new(prs)
    title(s, "Step 1", "My model on Germany, as it is", n, crest)
    rows = [["test", "model", "score"],
            ["real German roads (highD, no labels): who breaks a rule later", "formula as it is", "AUC 0.92"],
            ["", "agent trained in the simulator only", "AUC 0.89"],
            ["simulated autobahn (true labels)", "agent, original inputs", "72.9%"],
            ["", "+ new signals (speed vs limit, vs traffic)", "80.7%"],
            ["", "+ reward knobs, one agent, no retraining", "79.6%"]]
    table(s, MX, 1.6, SW - 2 * MX, 3.9, rows, col_w=[5.6, 4.6, SW - 2 * MX - 10.2], size=16, left_cols={0, 1})
    take(s, "works as it is; the new signals help most; the knobs keep it without retraining")
    notes(s, "Real German drone data has no driver labels, so the test is: from the first half of a car's track, will it "
             "break a rule (headway under 0.9 s or 20% over the limit) later. On the simulated autobahn the labels are true.")
    return s


def s_drivesafe(prs, crest, logo, n):
    s = new(prs)
    title(s, "Step 2", "DriveSafe vs mine vs a happy medium", n, crest)
    rows = [["formulation", "AUC (same 1,986 one-minute windows)"],
            ["mine: 4 continuous terms", f"{HM['ours, formula as is']:.3f}"],
            ["theirs: over the limit 15%, headway < 0.5 s, harsh brakes, harsh accel",
             f"{HM[[i for i in HM.index if i.startswith('theirs')][0]]:.3f}"],
            ["mine + their terms", f"{HM['ours + their terms']:.3f}"],
            ["happy medium: mine + their terms + 5 min memory", f"{HM['happy medium: ours + their terms + memory']:.3f}"],
            ["DriveSafe itself (last minute)", f"{HM['DriveSafe, last minute']:.3f}"]]
    table(s, MX, 1.6, SW - 2 * MX, 3.9, rows, col_w=[8.4, SW - 2 * MX - 8.4], size=16, left_cols={0},
          cell_fill=lambda r, c: TINT if r == 4 else None)
    take(s, "neither alone is best: the happy medium beats both")
    notes(s, "Same UAH data, same labels, every driver held out in turn. Their terms are thresholds and event counts; mine are "
             "continuous. Together they work best, and a memory of the last 5 minutes adds the rest.")
    return s


def s_kan(prs, crest, logo, n):
    s = new(prs)
    title(s, "Step 3", "How to engineer each term (KAN)", n, crest)
    rows = [["step", ""],
            ["1", "the KAN learns one curve per signal from labelled drivers"],
            ["2", "each curve is matched to x, x², x³, √x, |x| (best fit wins)"],
            ["3", "result: speed → v³, acceleration → straight |a|, gap → g²; |x| never wins (inputs already ≥ 0)"],
            ["4", "v³ is safe only if training covers high speeds: US jams only 0.74, with free flow 0.91 (Germany)"]]
    table(s, MX, 1.6, SW - 2 * MX, 3.9, rows, col_w=[0.9, SW - 2 * MX - 0.9], size=17, left_cols={1})
    take(s, "new formula: AI = 100 · (0.40 v³ + 0.10 |a| + 0.40 g² + 0.10 ℓ)")
    notes(s, "The KAN replaces each fixed shape with a learned curve; the curve's shape tells which power to use. The "
             "weights were then refitted with the new shapes (UAH 0.841 to 0.865).")
    return s


def s_knobs(prs, crest, logo, n):
    s = new(prs)
    title(s, "Hard part", "The tuning knobs of the agent", n, crest)
    rows = [["knob", "what it does", "turned on the autobahn"],
            ["wait cost", "how long the agent watches", "0.0005: 32 s, 81% · 0.008: 15 s, 76%"],
            ["miss penalty", "catching aggressive vs false alarms", "small (80% → 78%)"],
            ["danger factor", "hurry when the car is in danger", "small"],
            ["speed weight", "weight of absolute speed", "± 1 point"],
            ["lane wobble weight", "weight of lane wobble", "lower is better on the autobahn (+1 point)"],
            ["placeholder: g", "a road / country factor the agent learns", "next"]]
    table(s, MX, 1.6, SW - 2 * MX, 4.5, rows, col_w=[2.8, 4.6, SW - 2 * MX - 7.4], size=16, left_cols={1, 2},
          cell_fill=lambda r, c: TINT if r == 6 else None)
    take(s, "one agent, any setting, no retraining; costs about 2 points vs an agent trained for one setting")
    notes(s, "During training every episode gets random knob values and the agent sees them, so after training the knobs "
             "can be turned freely. The wait cost is the only strong knob.")
    return s


def s_cues(prs, crest, logo, n):
    s = new(prs)
    title(s, "Next", "Conditions and cues to add", n, crest)
    rows = [["situation", "how it enters the model", "now"],
            ["rain", "rain flag + slower, softer braking drivers", "agent 69% in rain vs 82% dry"],
            ["jittery driver (sudden braking)", "separate cue: harsh brakes per km, like DriveSafe", "in the happy medium"],
            ["go with the flow (limit 100, traffic 105)", "speed vs traffic: (v − v_traffic) / v_traffic", "in the model"],
            ["open speed (autobahn)", "no limit → judge speed against traffic only", "in the model"],
            ["output", "score + 3 cues (speed, following, jitter) instead of one number", "next"]]
    table(s, MX, 1.6, SW - 2 * MX, 4.2, rows, col_w=[3.7, 5.6, SW - 2 * MX - 9.3], size=15, left_cols={0, 1, 2})
    take(s, "data from CSV tracks (highD), not video: much faster")
    notes(s, "Rain is the SUMO weather scenario (everyone slower, softer braking). DriveSafe reports sub-scores next to the "
             "total; the same idea gives the model cues besides the score. A short paper draft (IEEE format) is attached.")
    return s


SLIDES = [s_title, s_overview, s_rewards, s_germany, s_drivesafe, s_kan, s_knobs, s_cues]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    B.TOTAL[0] = len(SLIDES)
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
    for i, fn in enumerate(SLIDES):
        add_transition(fn(prs, crest, logo, i + 1))
    prs.save(OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
