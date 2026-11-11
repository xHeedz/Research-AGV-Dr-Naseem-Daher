"""
10 slide deck for Dr. Daher's 9 Nov points: DriveSafe against this index, the KAN fitting, weights and parameters,
the reward, US to Germany to Lebanon, lessons learned. Same design system as scripts/build_long_deck.py.

    python scripts/build_nov9_deck.py
writes ../9-11-2026/DriveSafe vs Our Index.pptx and ../9-11-2026/Speaker Notes.html (+ .pdf with Chrome)
"""
import html
import json
import os
import subprocess
import sys
import tempfile
import zipfile

from pptx import Presentation
from pptx.util import Inches

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_long_deck as B  # noqa: E402
from build_long_deck import (BLUE, DEEP, GOLD, HEAD, INK, MAROON, MUTED, MX, NUM, SH, SW, TINT, WHITE, add_transition,  # noqa: E402
                             arrow, bullets, labelled, new, notes, rect, table, tb, title)
from paths import DATA_DIR, FIG_DIR  # noqa: E402

ROOT = os.path.abspath(os.path.join(DATA_DIR, "..", ".."))
OUT_DIR = os.path.join(ROOT, "9-11-2026")
OUT = os.path.join(OUT_DIR, "DriveSafe vs Our Index.pptx")
FIG = lambda n: os.path.join(FIG_DIR, n)  # noqa: E731
S = json.load(open(os.path.join(DATA_DIR, "nov9_summary.json")))
NOTES = []


def say(s, heading, text):
    notes(s, text)
    NOTES.append((heading, text))


def s_title(prs, crest, logo, n):
    s = new(prs, dark=True)
    s.shapes.add_picture(logo, Inches(MX), Inches(0.55), Inches(3.0))
    tb(s, MX, 2.35, 11, 0.4, "VIPP 301A  ·  MEETING 9 NOVEMBER 2026", size=13, color="E8C9CE", bold=True)
    tb(s, MX, 2.85, 12, 1.1, [[("DriveSafe vs Our Aggressiveness Index", {"font": HEAD, "size": 44, "color": WHITE})]])
    tb(s, MX, 4.05, 12, 0.6, [[("their formula  ·  our formula  ·  weights  ·  reward  ·  US → Germany → Lebanon  ·  lessons",
                                {"size": 18, "color": "E8C9CE"})]])
    tb(s, MX, 6.3, 8, 0.6, [[("Hadi Al Shmaissani", {"bold": True, "color": WHITE, "size": 16})],
                            [("Supervisor: Dr. Naseem Daher  ·  American University of Beirut", {"color": "E8C9CE", "size": 13})]])
    say(s, "Title", "Last meeting Dr. Daher asked for three things: open DriveSafe (the phone app that recorded and labelled "
        "the UAH dataset) and compare its formula to ours, explain why our weights and shapes are what they are, and show "
        "where the model goes next. One storyline, no new side branches: their formula, our formula, the score against "
        "theirs, why honest tests drop, the KAN fitting, weights and parameters, the reward, other countries, lessons.")
    return s


def s_drivesafe(prs, crest, logo, n):
    s = new(prs)
    title(s, "DriveSafe", "How DriveSafe scores a driver", n, crest)
    steps = [("1", "Phone sensors", "accelerometer, GPS,\ncamera (lane, car ahead),\nmap speed limit"),
             ("2", "Events", "acceleration over a\nthreshold → low /\nmedium / high event"),
             ("3", "7 sub-scores", "100 minus a penalty\nper event per km"),
             ("4", "Total + ratios", "total ≈ mean of 7;\nnormal / drowsy /\naggressive ratio"),
             ("5", "Trip memory", "the score moves\nslowly over the trip")]
    w, gap, y = 2.2, 0.27, 1.65
    for i, (k, head, sub) in enumerate(steps):
        x = MX + i * (w + gap)
        rect(s, x, y, w, 1.95, MAROON if i in (1, 2) else TINT)
        c = WHITE if i in (1, 2) else MAROON
        tb(s, x + 0.15, y + 0.12, w - 0.3, 0.4, f"{k}  {head}", size=15, color=c, bold=True)
        tb(s, x + 0.15, y + 0.6, w - 0.3, 1.3, sub, size=12.5, color=WHITE if i in (1, 2) else INK)
        if i < 4:
            arrow(s, x + w + 0.02, y + 0.97, x + w + gap - 0.02, y + 0.97)
    rows = [["what", "recovered rule (from the 40 UAH trips)", "fit"],
            ["event thresholds", "braking 0.11 / 0.19 / 0.44 g · accel 0.10 / 0.12 g · turning 0.12 / 0.21 g", ""],
            ["braking score", "S = 100 − 45·n_low − 191·n_med − 823·n_high   (events per km)", "R² 0.98"],
            ["acceleration score", "S = 100 − 42·n_low − 159·n_med", "R² 0.96"],
            ["turning score", "S = 100 − 73·n_low − 313·n_med", "R² 0.998"],
            ["aggressive ratio", "≈ 0.44 overspeeding + 0.44 car following + 0.12 the other five", "R² 0.96"],
            ["overspeeding / following", "share of time > 15% over the limit · share of time headway < 0.5 s", "r −0.91 / −0.97"]]
    table(s, MX, 3.85, SW - 2 * MX, 3.0, rows, col_w=[2.6, SW - 2 * MX - 4.3, 1.7], size=13, left_cols={1})
    say(s, "How DriveSafe scores a driver",
        "DriveSafe is the phone app the UAH authors built; the dataset's labels and scores come out of it. The paper could "
        "not be downloaded (the university server refuses the connection), so the rules were recovered from DriveSafe's own "
        "output files in the 40 trips: they are estimates, with the fit quality on the right. Step 2: an event is logged "
        "when acceleration crosses a threshold; 1 g is 9.81 m/s², so a medium brake is about 1.9 m/s². Step 3: each "
        "sub-score starts at 100 and loses points per event per kilometre; a medium event costs about four low ones, a hard "
        "brake about eighteen. Example: 0.1 medium brakes per km gives 100 − 19 = 81. Overspeeding and car following are not "
        "events: they follow the share of time more than 15% over the limit and the share of time closer than 0.5 s. The "
        "aggressive verdict is almost only those two (44% each). Weaving and drifting feed the drowsy verdict.")
    return s


def s_side(prs, crest, logo, n):
    s = new(prs)
    title(s, "Side by side", "Their formula and ours", n, crest)
    rows = [["", "DriveSafe", "our index"],
            ["unit of evidence", "count of threshold events per km", "mean of continuous terms per window"],
            ["acceleration", "events over 0.10 to 0.44 g", "(|a| / 5 m/s²)²"],
            ["speed", "share of time > 15% over the limit", "v / 150 km/h   (+ v vs limit, v vs traffic)"],
            ["following", "share of time headway < 0.5 s", "(1 − gap / 50 m)² mixed with (1 − THW / 3 s)²"],
            ["combination", "aggr. ratio ≈ 0.44 speed + 0.44 following + 0.12 rest",
             "AI = 100 · (0.25 v + 0.35 a² + 0.30 g + 0.10 ℓ)"],
            ["memory", "trip long (same score 5 min later: r 0.91)", "none, 10 s or 60 s window (r 0.45)"],
            ["output", "score 0 to 100 + 3 ratios", "score 0 to 100, cut-offs 19 / 27.5"],
            ["built on", "tuned by its authors on these same drives", "fitted on UAH + SUMO, tested on held out drivers"]]
    table(s, MX, 1.65, SW - 2 * MX, 5.1, rows, col_w=[2.4, 5.0, SW - 2 * MX - 7.4], size=14, left_cols={1, 2},
          cell_fill=lambda r, c: TINT if r in (3, 4, 6) and c > 0 else None)
    tb(s, MX, 6.85, 12, 0.35, "shaded rows: where they differ most", size=12, color=MUTED)
    say(s, "Their formula and ours",
        "Three real differences (shaded). Speed: we use absolute speed over 150 km/h, they use how far above the posted "
        "limit, which is a fairer question (90 km/h is calm on a motorway, aggressive in town). Following: we use a smooth "
        "closeness term, they count only very close following, under half a second, which is the clearly dangerous part. "
        "Memory: their score carries the whole trip; ours forgets everything older than the window. Acceleration is where "
        "we put the most weight (0.35), they put almost none (0.04 of the aggressive ratio). Last row: DriveSafe was built "
        "by the people who recorded and labelled the dataset, on these drives, so its scores are not a held out test.")
    return s


def s_score(prs, crest, logo, n):
    s = new(prs)
    title(s, "Score against theirs", "Same windows, same labels: DriveSafe wins, and why", n, crest)
    s.shapes.add_picture(FIG("pres_ds_vs_ours.png"), Inches(MX), Inches(1.5), width=Inches(8.6))
    th = S["thresholds"]["formulas"]
    cards = [("0.992 vs 0.888", "DriveSafe vs our formula,\n60 s windows"),
             ("0.888 → 0.949", "our formula + 5 min memory"),
             (f"{th['reference terms']['uah_lodo']:.3f} → {th['+ DriveSafe thresholds']['uah_lodo']:.3f}",
              "+ their 'over the limit' term,\nreal drivers, driver held out")]
    for i, (big, sub) in enumerate(cards):
        y = 1.6 + i * 1.75
        rect(s, 9.55, y, 3.2, 1.5, MAROON if i == 0 else TINT)
        tb(s, 9.75, y + 0.15, 2.9, 0.6, [[(big, {**NUM, "size": 24, "color": WHITE if i == 0 else MAROON})]])
        tb(s, 9.75, y + 0.75, 2.9, 0.7, sub, size=12, color="E8C9CE" if i == 0 else INK)
    say(s, "Score against theirs",
        "AUC = chance that a random aggressive window scores above a random normal one (1 perfect, 0.5 coin flip). On the "
        "same 1,986 one minute windows of the 28 normal and aggressive trips, DriveSafe reaches 0.992, our formula 0.888, "
        "extended 0.909. Whole trips: DriveSafe 1.000, ours 0.995, so on trips we are equal; the gap is on short windows. "
        "Right chart: give our formula a memory (a running average over the last minutes) and it climbs to 0.949 at 5 min, "
        "so two thirds of the gap is memory, not a better measurement. The rest: in the first 2 minutes of a trip DriveSafe "
        "still gets 0.951 against our 0.785, which is their threshold design (very close following, over the limit). Third "
        "card: adding their 'share of time more than 15% over the limit' as a fifth term lifts real drivers from "
        f"{th['reference terms']['uah_lodo']:.3f} to {th['+ DriveSafe thresholds']['uah_lodo']:.3f} (weights refitted, "
        f"each driver held out in turn) while SUMO stays the same ({th['reference terms']['sumo_AN']:.3f} → "
        f"{th['+ DriveSafe thresholds']['sumo_AN']:.3f}). Their 'under 0.5 s' term got weight 0: our gap term already "
        "carries it. This threshold test uses its own 10 s windows and a coarser 0.1 weight grid, so its starting point "
        "(0.793) is below the 0.841 quoted elsewhere: compare the two numbers of this row with each other only.")
    return s


def s_drops(prs, crest, logo, n):
    s = new(prs)
    title(s, "Honest tests", "Accuracy drops on honest tests, and each drop has a reason", n, crest)
    rows = [["test", "easy", "honest", "why it drops"],
            ["whole trip → 1 minute → first 2 min", "0.995", "0.888 → 0.785",
             "labels are per trip: a calm minute of an 'aggressive' trip is still labelled aggressive"],
            ["SUMO drivers → real drivers (KAN)", "0.917", "0.894",
             "real drivers are noisier, and 6 drivers is a small test set"],
            ["simulated autobahn → real German roads", "80.7%", "AUC 0.50 (inD, rounD)",
             "agent trained on 17 and 88 rule breakers learns 'never' (a constant)"],
            ["weights best for one data set → the other", "0.865 real", "0.700 SUMO",
             "real and simulated drivers want different weights (next slides)"],
            ["one cut-off 27.5 everywhere", "SUMO normal: 2% flagged", "UAH normal: 27% flagged",
             "the cut-off reads the speed of the road, not the driver"],
            ["DriveSafe on its own data", "0.992", "not testable",
             "tuned by its authors on the same drives: no held out test exists"]]
    table(s, MX, 1.65, SW - 2 * MX, 4.9, rows, col_w=[3.5, 1.9, 2.2, SW - 2 * MX - 7.6], size=13.5, left_cols={3})
    tb(s, MX, 6.75, 12, 0.4, "rule: report the honest number, with its reason next to it", size=13, color=MAROON, bold=True)
    say(s, "Honest tests drop",
        "Dr. Daher's point: if accuracy does not drop on a harder test, something is leaking. Each row is the same model on "
        "an easy test and on an honest one. Row 1: whole trips are easy because the trip label is a property of the whole "
        "trip; one minute is harder; the first two minutes are hardest because the score has seen nothing yet. Row 3: the "
        "agent that looked good on the simulated autobahn collapses on real urban German data because almost nobody breaks "
        "the rule there, so 'always say no' is the best it can learn; the plain formula holds (0.80 to 0.96). Row 5: the "
        "same cut-off flags 27% of normal Spanish highway minutes and 2% of normal SUMO minutes. Last row: DriveSafe's 0.992 "
        "cannot be checked the same way, because it was built on the very drives it is scored on.")
    return s


def s_kan(prs, crest, logo, n):
    s = new(prs)
    title(s, "KAN, re-explained", "How the curves were fitted, and which shape wins", n, crest)
    s.shapes.add_picture(FIG("kan_curves.png"), Inches(MX), Inches(1.45), height=Inches(5.75))
    rows = [["input", "real (UAH)", "SUMO"],
            ["speed", "x³  (R² 0.99)", "x²  (1.00)"],
            ["acceleration", "x  (1.00)", "√x  (1.00)"],
            ["gap", "x²  (0.99)", "x³  (0.93)"],
            ["lane offset", "x  (1.00)", "x  (1.00)"],
            ["speed vs limit", "√x  (0.97)", "x  (1.00)"]]
    table(s, 7.75, 1.55, 5.0, 2.9, rows, col_w=[1.8, 1.6, 1.6], size=13)
    rows2 = [["formula", "real", "SUMO"],
             ["v linear, a²  (today)", "0.841", "0.858"],
             ["v³, a straight  (KAN)", "0.865", "0.878"]]
    table(s, 7.75, 4.65, 5.0, 1.25, rows2, col_w=[2.6, 1.2, 1.2], size=13)
    tb(s, 7.75, 6.05, 5.0, 1.1, [[("fit: each curve vs x, x², x³, √x, |x|, eˣ → highest R²; "
                                  "simpler shape kept if within 0.01", {"size": 12, "color": MUTED})]])
    say(s, "KAN, re-explained",
        "A KAN (Kolmogorov Arnold network) gives each input its own learned curve instead of one fixed weight, then adds "
        "the curves. Each panel is one input: horizontal axis the input (scaled 0 to 1), vertical axis how much it pushes "
        "toward 'aggressive'. Blue = learned on real UAH drivers, red = on SUMO. Fitting, step by step: (1) each curve is a "
        "sum of 5 small cubic bumps (B-splines) whose heights are trained; (2) after training, the curve is sampled at 100 "
        "points; (3) each simple shape a·f(x) + c, with f = x, x², x³, √x, |x|, eˣ, is fitted to those points by least "
        "squares; (4) the shape with the highest R² wins, and a simpler shape wins if it is within 0.01. R² = how much of "
        "the curve the shape explains (1 = all). Results: on real drivers speed comes out cubed (it matters only at high "
        "speed), acceleration straight (squaring it is not supported by the data), the gap squared, as we had. |x| never won "
        "because the inputs are already magnitudes (never negative). Bottom table: putting the two KAN shapes into the closed "
        "formula and refitting the weights lifts real drivers 0.841 → 0.865 and SUMO 0.858 → 0.878 (aggressive vs normal), "
        "but normal vs conservative drops slightly (0.787 → 0.772). Headway, TTC and speed vs traffic rest on few points: not "
        "trusted.")
    return s


def s_weights(prs, crest, logo, n):
    s = new(prs)
    title(s, "Weights", "Choosing weights: two goals, a bumpy surface", n, crest)
    s.shapes.add_picture(FIG("pres_pareto.png"), Inches(MX), Inches(1.45), width=Inches(9.4))
    w = S["weights"]
    bullets(s, 10.25, 1.7, 2.9, [f"{w['n_candidates']:,} weight sets tried", "no set is best on both",
                                f"{w['local_maxima']} separate peaks", f"{w['within_0.01_of_best_criterion']} sets within 0.01 of best",
                                "ours sits on the front"], size=14, step=0.75)
    eq = "max over w ≥ 0, Σw = 1:   ⅓ [ AUC_real(w) + AUC_SUMO,A/N(w) + AUC_SUMO,N/C(w) ]"
    tb(s, MX, 5.4, 12, 0.5, [[(eq, {"size": 16, "color": INK, "font": HEAD})]])
    tb(s, MX, 5.95, 12, 1.2, [[("multi objective: real and simulated drivers pull the weights apart.  non convex: AUC counts "
                                "rankings, so it jumps in steps; gradients get stuck, so every grid point is checked "
                                "(0.05 steps).", {"size": 13, "color": MUTED})]])
    say(s, "Choosing weights",
        "How the weights are obtained: every combination of four weights in steps of 0.05 that adds up to 1 (1,771 "
        "combinations) is scored, and the one with the best average AUC over three tests is kept (equation). Left chart: "
        "each dot is one weight set, placed by its AUC on real drivers (horizontal) and on SUMO drivers (vertical). The red "
        "line is the Pareto front: the sets that cannot be improved on one goal without losing on the other. Best for real "
        f"drivers alone: {w['best_uah']['w']} (acceleration heavy), real {w['best_uah']['uah']}, but SUMO only "
        f"{w['best_uah']['sumo']}. Best for SUMO: {w['best_sumo']['w']}, SUMO {w['best_sumo']['sumo']}, real "
        f"{w['best_sumo']['uah']}. Our weights 0.25/0.35/0.30/0.10 (star) sit on the front, between the two: real "
        f"{w['reference']['uah']}, SUMO {w['reference']['sumo_AN']}. Optimal here means Pareto optimal for these signals: "
        "no other set is better on both. Right chart: walking in a straight line from one best set to the other, the "
        f"criterion goes up, down, and up again; on the whole grid there are {w['local_maxima']} separate peaks. That is "
        "what non convex means in practice, and why a full grid search is used instead of gradient descent. Also, "
        f"{w['within_0.01_of_best_criterion']} sets are within 0.01 of the best, so the exact weights matter less than which "
        "terms are in the formula.")
    return s


def s_params_reward(prs, crest, logo, n):
    s = new(prs)
    title(s, "Parameters and reward", "Which parameters matter, and what the reward asks for", n, crest)
    s.shapes.add_picture(FIG("pres_sensitivity.png"), Inches(MX), Inches(1.4), width=Inches(9.0))
    bullets(s, 9.85, 1.6, 3.1, ["only 2 of 6 matter:", "speed scale 150 km/h", "the cut-off 27.5",
                               "gap, headway, lane, accel scales: ± 0.02"], size=13.5, step=0.55)
    tb(s, MX, 4.6, 12.2, 0.4, "reward of the labelling agent, term by term", size=14, color=MAROON, bold=True)
    rows = [["term", "value", "asks the agent to", "plain → risk reward"],
            ["right label", "+1", "be correct", "balanced acc. 0.795 → 0.797"],
            ["wrong label", "−1", "not guess", ""],
            ["each second waited", "−0.002 · (1 + 5 dₜ)", "decide faster when the car is in danger", "seconds 35.1 → 31.4"],
            ["missed aggressive", "−(1 + 2 · max dₜ)", "never miss a dangerous driver", "time to flag dangerous 22.3 → 19.3 s"]]
    table(s, MX, 5.0, SW - 2 * MX, 1.95, rows, col_w=[2.4, 2.4, 3.9, SW - 2 * MX - 8.7], size=12.5, left_cols={2, 3})
    tb(s, MX, 7.0, 12, 0.3, "dₜ = danger of second t = max[(1 − TTC/4 s)², (1 − headway/1 s)²]", size=11, color=MUTED)
    say(s, "Parameters and reward",
        "Sensitivity: each constant of the formula multiplied by 0.5 to 1.5 with the weights fixed. Left and middle: ranking "
        "(AUC) on real and SUMO drivers. Only the speed scale really matters: at 75 km/h every motorway car saturates the "
        "speed term and the term stops separating anyone (real 0.833 → 0.717 at half). The gap, headway, lane and "
        "acceleration scales move AUC by about 0.02. Right: labels (balanced accuracy) depend strongly on the cut-off; 0.75× "
        "or 1.25× already loses 6 to 19 points. DriveSafe's own parameters are of the same kind (0.11 g, 15%, 0.5 s) and are "
        "also hand set. Reward: four parts. +1 right, −1 wrong. Each second of waiting costs a little, five times more when "
        "the car is in danger (danger from time to collision under 4 s or headway under 1 s). Missing an aggressive driver "
        "costs up to 3 if it was dangerous. Plain vs risk reward on the SUMO test drivers: the same accuracy, but decisions "
        "4 s sooner and dangerous drivers flagged 3 s sooner. So the risk part changes when the agent decides, not how "
        "accurate it is. The Gaussian agent uses another reward: the log likelihood of the true value, which rewards a "
        "correct guess and an honest spread.")
    return s


def s_countries(prs, crest, logo, n):
    s = new(prs)
    title(s, "Generalization", "US → Germany → Lebanon: what travels and what does not", n, crest)
    s.shapes.add_picture(FIG("pres_countries.png"), Inches(MX), Inches(1.45), width=Inches(7.6))
    rows = [["", "travels", "does not travel"],
            ["", "the ranking (formula AUC on real German data 0.80 to 0.96, no retraining)",
             "fixed cut-offs and absolute speed"]]
    tb(s, MX, 4.75, 7.6, 0.35, "what travels", size=13, color=MAROON, bold=True)
    bullets(s, MX, 5.1, 7.6, ["the ranking: formula on real German data, AUC 0.80 to 0.96, no retraining",
                              "relative terms: speed vs limit, vs traffic, headway in seconds"], size=13, step=0.45)
    tb(s, MX, 6.05, 7.6, 0.35, "what does not", size=13, color=MAROON, bold=True)
    bullets(s, MX, 6.4, 7.6, ["one cut-off, absolute speed, agents trained on rare violators"], size=13, step=0.45)
    del rows
    steps = [("1", "Record", "phone app like DriveSafe (GPS, IMU, camera) on 10 to 20 Beirut drivers; OSM speed limits"),
             ("2", "Relative terms", "speed vs limit and vs traffic, headway in s, + DriveSafe 'over 15%'"),
             ("3", "Local cut-offs", "percentile among Lebanese normal drivers in the same road and traffic"),
             ("4", "Beirut in SUMO", "OSM network, driver types calibrated to the recordings"),
             ("5", "Validate", "rule test as on German data + a few labelled trips")]
    tb(s, 8.5, 1.5, 4.3, 0.4, "Lebanon, step by step", size=15, color=MAROON, bold=True)
    for i, (k, head, sub) in enumerate(steps):
        y = 1.95 + i * 1.03
        B.circle_num(s, 8.5, y + 0.05, k, d=0.42)
        tb(s, 9.05, y, 3.8, 0.35, head, size=13.5, color=INK, bold=True)
        tb(s, 9.05, y + 0.32, 3.8, 0.7, sub, size=11, color=MUTED)
    c = {r["dataset"]: r for r in __import__("pandas").read_csv(os.path.join(DATA_DIR, "nov9_countries.csv")).to_dict("records")}
    say(s, "US to Germany to Lebanon",
        "Chart: the same formula and the same cut-off on every data set we have. Normal Spanish highway drivers are flagged "
        f"{100 * c['UAH Spain, normal']['share_aggressive']:.0f}% of the time, German autobahn traffic "
        f"{100 * c['highD (Germany, autobahn)']['share_aggressive']:.0f}%, US jams "
        f"{100 * c['NGSIM US-101 (USA, jam)']['share_aggressive']:.0f}%, German roundabouts 1%, dense Athens traffic "
        f"{100 * c['pNEUMA (Athens, dense urban)']['share_aggressive']:.0f}%. The share follows the median speed of the road, "
        "not the drivers: a fixed cut-off does not travel. The ranking does: on real German data, predicting who breaks a "
        "rule later, the formula reached AUC 0.92 highD, 0.87 exiD, 0.94 inD, 0.80 rounD, 0.96 uniD without retraining. "
        "Germany worked best with relative features (speed vs limit and vs traffic): 80.7% on the simulated autobahn against "
        "72.9% with plain features. Lebanon: no labelled Lebanese data exists, and Athens (pNEUMA) is the closest proxy we "
        "have (dense, slow, mixed traffic, scooters). Plan: (1) record Beirut drivers the way UAH did, with a phone app; "
        "(2) use only relative terms, since limits are often not posted or followed, so 'vs traffic' matters more than "
        "'vs limit'; (3) set cut-offs as percentiles of local normal drivers in the same road type and traffic; (4) build a "
        "Beirut SUMO network from OpenStreetMap and calibrate driver types to the recordings, as was done for tau against "
        "NGSIM; (5) validate with the same rule test used on German data and a few labelled trips.")
    return s


def s_lessons(prs, crest, logo, n):
    s = new(prs)
    title(s, "Lessons learned", "What changes from here", n, crest)
    th = S["thresholds"]["formulas"]
    rows = [["lesson", "change", "evidence"],
            ["memory explains most of DriveSafe's lead", "add a 5 min running average to the score",
             "0.888 → 0.949 (DriveSafe 0.992)"],
            ["'over the limit' beats absolute speed", "add DriveSafe's '> 15% over the limit' term",
             f"real {th['reference terms']['uah_lodo']:.3f} → {th['+ DriveSafe thresholds']['uah_lodo']:.3f}, SUMO equal"],
            ["the KAN shapes help real drivers", "speed cubed, acceleration straight", "0.841 → 0.865 real, 0.858 → 0.878 SUMO"],
            ["weights: a trade-off, not one optimum", "report the Pareto front and both AUCs", "4 peaks, 40 sets within 0.01"],
            ["only speed scale and cut-off matter", "cut-offs per road and traffic (percentiles)", "± 0.02 for the other scales"],
            ["trip labels cap window accuracy", "event level labels (DriveSafe events, rule breaks)", "first 2 min 0.785"],
            ["agents did not beat the formula on real data", "one core model: formula + memory + thresholds", "German: formula 0.80 to 0.96"]]
    table(s, MX, 1.6, SW - 2 * MX, 5.2, rows, col_w=[4.2, 4.5, SW - 2 * MX - 8.7], size=13.5, left_cols={0, 1, 2})
    say(s, "Lessons learned",
        "Seven lessons, each with the change it causes and the number behind it. The main one: stop adding branches. The "
        "core model becomes the closed form formula with the KAN shapes, DriveSafe's 'over the limit' term and a memory of "
        "the last few minutes; every new idea is judged by whether it beats that on an honest test (driver held out, or a "
        "new country). Next steps in order: implement those three changes and rerun the DriveSafe comparison; cut-offs as "
        "percentiles per road and traffic; event level labels from DriveSafe's event files; then the Lebanon recording plan.")
    return s


SLIDE_FNS = [s_title, s_drivesafe, s_side, s_score, s_drops, s_kan, s_weights, s_params_reward, s_countries, s_lessons]


def notes_pdf():
    body = "".join(f"<div class='slide'><div class='n'>SLIDE {i + 1}</div><h2>{html.escape(h)}</h2>"
                   f"<div class='say'>{html.escape(t)}</div></div>" for i, (h, t) in enumerate(NOTES))
    css = ("body{font-family:Helvetica,Arial,sans-serif;font-size:11.5pt;line-height:1.45;color:#231a1c;max-width:720px;"
           "margin:28px auto}h1{font-size:18pt;color:#7a1f2b}.slide{border-top:1px solid #e9e2e3;padding:10px 0 6px;"
           "page-break-inside:avoid}.n{color:#7a1f2b;font-weight:bold;font-size:10pt}h2{font-size:13.5pt;margin:2px 0 4px}"
           ".say{background:#fbf3f4;border-left:3px solid #7a1f2b;padding:6px 10px}")
    page = os.path.join(OUT_DIR, "Speaker Notes.html")
    open(page, "w").write(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"
                          f"<h1>Speaker notes: DriveSafe vs Our Index</h1>{body}</body></html>")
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
