"""
Polish of Hadi's edited deck (Keynote file exported to PowerPoint, the .key itself is not touched): his slide choice and
order stay; plain slides styled, slide numbers fixed, two Germany slides added, plain speaker notes.

    python scripts/polish_final_deck.py <exported.pptx>

Writes ../26-10-2026/Progress Presentation FINALIZED POLISHED.pptx and Speaker Notes FINALIZED.pdf / .html
"""
import html
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_long_deck import (BLUE, DATA_DIR, GOLD, GREY, HEAD, INK, LINE, MAROON, MUTED, MX, NUM, OUT_DIR, SW, TINT,  # noqa: E402
                             TOTAL, WHITE, add_transition, arrow, bullets, circle_num, heat, labelled, new, rect, table,
                             tb, title)

OUT = os.path.join(OUT_DIR, "Progress Presentation FINALIZED POLISHED.pptx")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def clear(s):
    for sh in list(s.shapes):
        sh._element.getparent().remove(sh._element)


def walk(shapes):
    for sh in shapes:
        if sh.shape_type == 6:          # group
            yield from walk(sh.shapes)
        else:
            yield sh


def replace_text(s, old, new_text):
    """replace inside one run, keeping its format; False when the text is not found"""
    found = False
    for sh in walk(s.shapes):
        frames = []
        if sh.has_text_frame:
            frames.append(sh.text_frame)
        if getattr(sh, "has_table", False) and sh.has_table:
            frames += [c.text_frame for r in sh.table.rows for c in r.cells]
        for tf in frames:
            for p in tf.paragraphs:
                for r in p.runs:
                    if old in r.text:
                        r.text = r.text.replace(old, new_text)
                        found = True
    return found


def must(s, old, new_text):
    assert replace_text(s, old, new_text), old


def s_signals(s, n, crest):
    clear(s)
    title(s, "Agents", "The new signals", n, crest)
    rows = [["new signal", "what it asks", "example"],
            ["Speed vs limit", "how fast compared to the road's limit?", "100 km/h in a 120 zone is 17% under, in an 80 zone 25% over"],
            ["Speed vs traffic", "how fast compared to the cars around?", "90 km/h when everyone does 60: raw speed can't show this"],
            ["IDM residual (physics)", "how different from what a textbook calm driver would do right here?",
             "the model says brake gently, the driver speeds up: big residual"],
            ["Danger", "is a crash close?", "time to collision under 4 s, or under 1 s behind the car ahead"]]
    table(s, MX, 1.6, SW - 2 * MX, 3.9, rows, col_w=[2.7, 4.5, 4.93], size=15, left_cols=[0, 1, 2])
    bullets(s, MX, 5.85, 12, ["old inputs describe the car alone; new ones compare it to its situation",
                              "4 measurements, 5 new agent inputs: from 8 to 13"], size=15, step=0.5)


def s_expert(s, n, crest):
    clear(s)
    title(s, "Scenario experts", "What is an expert?", n, crest)
    tb(s, MX, 1.55, 12, 0.5, "A copy of the same agent (same network, same training, PPO) that has only ever seen one type of road",
       size=17)
    cards = [("highway", "trained and tested only on highway traffic, including jams and merges"),
             ("urban", "only on city intersections and roundabouts"),
             ("weather", "only on the slippery-road scenario")]
    w = (SW - 2 * MX - 0.6) / 3
    for i, (t, d) in enumerate(cards):
        x = MX + i * (w + 0.3)
        rect(s, x, 2.4, w, 2.5, TINT)
        labelled(s, x + 0.3, 2.65, w - 0.6, 0.8, f"{t} expert", size=17, shape=MSO_SHAPE.OVAL)
        tb(s, x + 0.3, 3.65, w - 0.6, 1.1, d, size=14, align=PP_ALIGN.CENTER)
    bullets(s, MX, 5.3, 12, ["each gets 1 million training steps on its own road type",
                             "it is not told the road type: it only ever sees one",
                             "the state machine is a fixed rule: urban road, ask the urban expert"], size=15, step=0.5)


def s_action_space(s, n, crest):
    clear(s)
    title(s, "New direction", "A new action space: from buttons to two numbers", n, crest)
    tb(s, MX, 1.55, 5.7, 0.4, "BEFORE: press one button", size=13, color=MUTED, bold=True)
    for i, t in enumerate(("wait", "conservative", "normal", "aggressive")):
        labelled(s, MX, 2.0 + i * 0.68, 2.6, 0.58, t, fill=TINT, color=MAROON, size=14)
    tb(s, MX + 2.85, 2.05, 2.9, 2.5, ["the labels need cut-offs", "the truth is 3 boxes", "no sense of how sure it is"],
       size=14, color=MUTED)
    arrow(s, 6.05, 3.25, 6.85, 3.25)
    tb(s, 7.05, 1.55, 5.7, 0.4, "NOW: say two numbers, every second", size=13, color=MAROON, bold=True)
    for i, (sym, t, d) in enumerate((("μ", "best guess", "how aggressive, 0 to 1"), ("σ", "spread", "how unsure: small = confident"))):
        y = 2.0 + i * 1.36
        rect(s, 7.05, y, 5.68, 1.2, MAROON)
        tb(s, 7.3, y + 0.12, 1.1, 1.0, [[(sym, {**NUM, "size": 40, "color": WHITE})]])
        tb(s, 8.4, y + 0.2, 4.2, 0.9, [[(t, {"bold": True, "size": 17, "color": WHITE})], [(d, {"size": 14, "color": "E8C9CE"})]])
    bullets(s, MX, 4.95, 12.1, ["truth: every simulated car has its own aggressiveness from 0 to 1, not one of three boxes",
                                "reward: how likely the true value is under the guess, so confidently wrong and vague both cost points",
                                "after 60 s it ranks drivers at 0.88; the old formula, calibrated the same way, at 0.68",
                                "the same idea without RL (a plain network) gets 0.89: the gain is the output, not RL"], size=14, step=0.47)


def s_what_changed(prs, n, crest):
    s = new(prs)
    title(s, "Germany", "What changed in the model to move to Germany", n, crest)
    rows = [["", "before (agent A)", "after (agent B)", "why it travels"],
            ["speed", "raw km/h", "speed vs limit, speed vs traffic", "same meaning in any country"],
            ["behaviour", "formula terms only", "IDM residual: distance from a calm driver, with the local limit",
             "a physics model, not fitted to one road"],
            ["danger", "gap only", "time to collision and headway", "a crash is a crash everywhere"],
            ["no speed limit", "not in the inputs", "speed vs limit stays unknown, never 0", "left out, not read as calm"],
            ["agent inputs", "8", "13", ""]]
    table(s, MX, 1.55, SW - 2 * MX, 3.25, rows, col_w=[2.0, 2.2, 4.53, 3.4], size=13, left_cols=[0, 1, 2, 3])
    rect(s, MX, 5.0, 5.9, 1.6, TINT)
    tb(s, MX + 0.25, 5.1, 5.4, 0.35, "THE SAME 130 km/h", size=12, color=MAROON, bold=True)
    for i, (road, v) in enumerate((("100 zone", "+30%"), ("120 zone", "+8%"), ("no limit", "unknown"))):
        x = MX + 0.25 + i * 1.85
        tb(s, x, 5.45, 1.8, 0.7, [[(v, {**NUM, "size": 24, "color": MAROON})]])
        tb(s, x, 6.1, 1.8, 0.4, road, size=13)
    bullets(s, 6.85, 5.05, 5.9, ["simulator: new autobahn, 3 lanes, 120 km/h then no limit",
                                 "keep right, 15% trucks at 80 km/h",
                                 "also tried: German data + country flag (one-hot)"], size=13, step=0.47)
    add_transition(s)
    return s


def s_real_german(prs, n, crest):
    s = new(prs)
    title(s, "Germany", "On real German data: highD, exiD, inD, rounD, uniD", n, crest)
    r = pd.read_csv(os.path.join(DATA_DIR, "german_real.csv"))
    info = pd.read_csv(os.path.join(DATA_DIR, "german_real_data.csv")).set_index("dataset")
    m = r.groupby(["model", "dataset"])["auc"].mean().unstack()
    ds = ["highD", "exiD", "inD", "rounD", "uniD"]
    order = [("persistence", "baseline: broke rules before"), ("formula", "baseline: formula"),
             ("simulator only", "agent: simulator only"), ("all German", "agent: all German data"),
             ("this dataset", "agent: this dataset only")]
    rows = [["AUC, cars in unseen recordings"] + ds]
    vals = {}
    for i, (k, lab) in enumerate(order, 1):
        rows.append([lab] + [f"{m.loc[k, d]:.2f}" for d in ds])
        for j, d in enumerate(ds, 1):
            vals[(i, j)] = m.loc[k, d]
    rows.append(["cars tested (violators)"] + [f"{int(info.loc[d, 'test_cars']):,} ({int(info.loc[d, 'violators_test']):,})" for d in ds])
    table(s, MX, 1.55, SW - 2 * MX, 3.5, rows, col_w=[3.73, 1.68, 1.68, 1.68, 1.68, 1.68], size=13,
          cell_fill=lambda i, j: heat(vals[(i, j)], 0.5, 1.0) if (i, j) in vals else None)
    tb(s, MX, 5.15, 12.1, 0.4, "no driver labels here: from the first half of a track, predict a rule broken in the second half "
       "(under 0.9 s behind, or 20% over the limit)", size=12, color=MUTED)
    bullets(s, MX, 5.55, 12.1, REAL_BULLETS, size=13, step=0.38)
    add_transition(s)
    return s


REAL_BULLETS = ["trained only on the simulator, it holds up on real German data: 0.79 to 0.95",
                "German training: small gain on highD (0.89 to 0.92); in cities too few violators, it learns 'nobody' (0.50)",
                "no agent beats the best baseline; both baselines already see the rule in the first half (the gap)",
                "inD and uniD have only 17 and 5 violators in the test: too few to trust"]
NOTES = {
    7: "SAY: The grey dashed line is our rule: below 27.5 normal, above it aggressive, so one point flips the label. The maroon "
       "line is what the data really shows: the share of aggressive trips rises slowly with the score. 27% of windows sit "
       "within 2 points of a cut-off, so two near identical drivers can get opposite labels. That is what the second audit "
       "group was. Proposed solution: a borderline band. Between 25 and 30 say 'not sure yet' and keep watching.\n\nIF ASKED: "
       "Does it help? On real UAH drivers accuracy goes from 75.5% to 81.1%, but only on the 76% of windows it decides. Why not "
       "move the cut-off? The 50/50 point is 30.3 on real drivers and 26.9 on SUMO: one line cannot fit both.",
    10: "SAY: The waterfall said new signals added 7.3 points. These are the signals. The old inputs described the car on its "
        "own; the new ones compare it to its situation: to the limit, to the traffic, to what a calm driver would do, and to "
        "how close a crash is.\n\nIF ASKED: Is the 7.3 inflated? Partly. SUMO cars drive with the IDM model, so the IDM "
        "residual is an unusually good clue there (0.89 alone). It is still good on real UAH drivers (0.78).",
    12: "SAY: An expert is a copy of the same agent that has only ever seen one type of road. Highway: highway traffic, "
        "including jams and merges. Urban: intersections and roundabouts. Weather: the slippery-road scenario. Each gets 1 "
        "million training steps and is not told the road type, because it only ever sees one. The state machine is a fixed "
        "rule that picks the expert.\n\nIF ASKED: Did a car switch road type mid-drive? No. Each test car stayed on one road "
        "type, so the switching itself is not tested yet.",
    14: "SAY: This is the new direction, and it removes the cut-offs completely. Before, the agent pressed a button: wait, "
        "conservative, normal or aggressive. Now it says two numbers every second: a best guess and how unsure it is. The "
        "truth changed too: in SUMO every car has its own aggressiveness between 0 and 1, not one of three boxes. It is "
        "rewarded by how likely the true value is under its guess, so being confidently wrong and being vague both cost "
        "points. After 60 s it ranks drivers with 0.88 correlation; the old formula, calibrated the same way, gets "
        "0.68.\n\nIF ASKED: What is the 'direct' row? The same idea trained without reinforcement learning, just a network "
        "minimising the same loss. It is equally good (0.89), so the gain comes from the Gaussian output, not from RL itself.",
    15: "SAY: What I changed to move to Germany. A German road breaks raw speed: 130 km/h is 30% over in a 100 zone, 8% over "
        "in a 120 zone, and on an unlimited section there is no limit to compare to, so that term stays unknown, never 0. So "
        "instead of raw speed the agent gets speed relative to the limit and to the traffic, a physics signal, and a danger "
        "signal. That takes it from 8 inputs to 13. Then I built a German autobahn in the simulator to test it. I also tried "
        "adding German data and a country flag, a one-hot input.",
    16: "SAY: This is a simulated autobahn, not real data: 120 km/h, then no limit, keep right, trucks at 80 km/h. Agents "
        "trained on the other simulated roads, tested on autobahn drivers they never saw; each grey dot is one training run, "
        "maroon the mean. Old inputs: 73%. With the new relative signals: 80.7%, the same in every run. Adding German data "
        "and a country flag did not help yet; the German set is small.\n\nIF ASKED: Why simulate? On real German data "
        "nobody labelled the drivers, so the simulator is where the true type is known.",
    17: "SAY: Now the real data, five German drone datasets: highways (highD, exiD) and urban (inD, rounD, uniD). Nobody "
        "labelled these drivers, so the test is a prediction: from the first half of a car's track, will it break a rule in "
        "the second half? A rule means under 0.9 s behind the car ahead or 20% over the limit. Tested on recordings it never "
        "trained on. AUC: 0.5 coin flip, 1 perfect. The agent trained only on the simulator holds up: 0.79 to 0.95. Training "
        "on German data helps a little on highD and collapses in cities, where so few cars break a rule that it learns "
        "'nobody does'. No agent beats the best simple baseline on any dataset. Both baselines already see the rule in the first "
        "half, through the gap, so they are hard to beat here.\n\nIF ASKED: Is this aggressiveness? No, it is rule breaking, a stand-in. Real labels are the "
        "gap in these datasets. Tracks are also short: about 7 s of input.",
}


def main(src):
    prs = Presentation(src)
    slides = list(prs.slides)
    tmp = tempfile.mkdtemp()
    crest = os.path.join(tmp, "crest.png")
    pic = [sh for sh in slides[2].shapes if sh.shape_type == 13][0]
    open(crest, "wb").write(pic.image.blob)
    total = len(slides) + 2
    TOTAL[0] = total
    pos = {"signals": 10, "expert": 12, "action": 14, "changed": 15, "autobahn": 16, "real": 17, "next": 18}

    s_signals(slides[9], pos["signals"], crest)
    s_expert(slides[11], pos["expert"], crest)
    s_action_space(slides[13], pos["action"], crest)
    for i in (9, 11, 13):
        add_transition(slides[i])

    must(slides[3], "unknown values are never treated as 0 (sensors not measuring anything)", "unknown values are never treated as 0 (the sensor measured nothing)")
    must(slides[3], "Impossible values are removed (-35.5 m/s^2: harder braking than a race car)", "impossible values are removed (-35.5 m/s²: harder braking than a race car)")
    must(slides[14], "From American roads to the German autobahn", "From other roads to a simulated German autobahn")
    must(slides[14], "never saw a German road", "simulated autobahn, never trained on it")
    must(slides[14], "real highD", "real highD, formula")
    must(slides[14], "relative speeds + physics carry over between countries", "relative speeds + physics carry over to a new road")
    must(slides[14], "grey: each training seed, maroon: mean", "A old inputs · B + relative · C + German data, flag · D German only")
    must(slides[15], "German: more autobahn data for the one-hot agent", "real German data: a truth beyond rule breaking")

    for s in slides:
        for sh in list(walk(s.shapes)):
            if sh.has_text_frame and re.fullmatch(r"\s*\d+ / \d+\s*", sh.text_frame.text or ""):
                sh._element.getparent().remove(sh._element)
    numbered = []
    add_a = s_what_changed(prs, pos["changed"], crest)
    add_b = s_real_german(prs, pos["real"], crest)
    # order: new slides around Hadi's autobahn slide (index 14)
    ids = prs.slides._sldIdLst
    el = list(ids)
    a, b = el[-2], el[-1]
    ids.remove(a)
    ids.remove(b)
    ids.insert(14, a)
    ids.insert(16, b)
    for i, s in enumerate(prs.slides, 1):
        numbered.append(s)
        has_n = any(sh.has_text_frame and re.fullmatch(r"\s*\d+ / \d+\s*", sh.text_frame.text or "") for sh in s.shapes)
        dark = i in (1, 2, pos["next"])
        if not has_n and not dark:
            tb(s, SW - MX - 1.0, 7.05, 1.0, 0.3, f"{i} / {total}", size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    for i, s in enumerate(prs.slides, 1):
        if i in NOTES:
            s.notes_slide.notes_text_frame.text = NOTES[i]
    prs.save(OUT)
    print("written", OUT, len(prs.slides), "slides")
    write_notes(prs)


def write_notes(prs):
    css = ("body{font-family:Helvetica,Arial,sans-serif;font-size:11.5pt;line-height:1.45;color:#231a1c;max-width:720px;margin:28px auto}"
           "h1{font-size:18pt;color:#7a1f2b}.slide{border-top:1px solid #e9e2e3;padding:10px 0 6px;page-break-inside:avoid}"
           ".n{color:#7a1f2b;font-weight:bold;font-size:10pt}.say{background:#fbf3f4;border-left:3px solid #7a1f2b;padding:6px 10px;margin:4px 0;white-space:pre-wrap}")
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Speaker Notes</title><style>{css}</style></head><body>",
             "<h1>speaker notes: progress presentation</h1>"]
    for i, s in enumerate(prs.slides, 1):
        t = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        head = t[1] if len(t) > 1 else "Video"
        note = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        parts.append(f"<div class='slide'><div class='n'>SLIDE {i}: {html.escape(head)}</div><div class='say'>{html.escape(note)}</div></div>")
    parts.append("</body></html>")
    out = os.path.join(OUT_DIR, "Speaker Notes FINALIZED.html")
    open(out, "w").write("\n".join(parts))
    if os.path.exists(CHROME):
        pdf = os.path.join(OUT_DIR, "Speaker Notes FINALIZED.pdf")
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", "file://" + out],
                       check=True, capture_output=True)
        print("written", pdf)


if __name__ == "__main__":
    main(sys.argv[1])
