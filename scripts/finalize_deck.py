"""
Last pass on Hadi's FINALLLLL deck (Keynote export): slide numbers, the "Improved model" row of the real German table from
data/german_real_fsm.csv (mean over seeds, same cars as the rest of the table), speaker notes. Nothing else changes.

    python scripts/finalize_deck.py <exported.pptx>

Writes ../26-10-2026/FINAL Presentation.pptx and Speaker Notes FINAL.pdf / .html
"""
import os
import re
import sys

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_long_deck import DATA_DIR, OUT_DIR, heat  # noqa: E402
from organize_final_deck import NUM, by_title, write_notes  # noqa: E402
from polish_final_deck import walk  # noqa: E402

OUT = os.path.join(OUT_DIR, "FINAL Presentation.pptx")
ROW = "Improved model (FSM & Signals)"
CONFIG = "signals + FSM"


def main(src):
    prs = Presentation(src)
    total = len(prs.slides)
    for i, s in enumerate(prs.slides, 1):
        for sh in walk(s.shapes):
            if sh.has_text_frame and NUM.fullmatch(sh.text_frame.text or ""):
                runs = [r for p in sh.text_frame.paragraphs for r in p.runs]
                runs[0].text = f"{i} / {total}"
                for r in runs[1:]:
                    r.text = ""
    s = by_title(prs, "On real German data: highD, exiD, inD, rounD, uniD")
    table = next(sh for sh in s.shapes if getattr(sh, "has_table", False) and sh.has_table).table
    row = next(r for r in table.rows if r.cells[0].text == ROW)
    head = [c.text for c in table.rows[0].cells]
    r = pd.read_csv(os.path.join(DATA_DIR, "german_real_fsm.csv"))
    auc = r[r["model"] == CONFIG].groupby("dataset")["auc"].mean()
    for j, ds in enumerate(head[1:], 1):
        cell = row.cells[j]
        runs = cell.text_frame.paragraphs[0].runs
        runs[0].text = f"{auc[ds]:.2f}"
        for x in runs[1:]:
            x.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor.from_string(heat(auc[ds], 0.5, 1.0))
    n = s.notes_slide.notes_text_frame
    print("row:", {d: round(float(auc[d]), 3) for d in head[1:]})
    n.text = NOTE.format(**{d: f"{auc[d]:.2f}" for d in head[1:]})
    prs.save(OUT)
    print("written", OUT, total, "slides")
    write_notes(prs)


NOTE = ("SAY: Real German data, five drone datasets: highways (highD, exiD) and urban (inD, rounD, uniD). Nobody labelled these "
        "drivers, so the test is a prediction: from the first half of a car's track, will it break a rule in the second half? A "
        "rule means under 0.9 s behind the car ahead, or 20% over the limit. Violators are the cars that do. Tested on recordings "
        "never used in training. AUC: 0.5 coin flip, 1 perfect. Formula: no training. Simulator only: the agent with the new "
        "signals, trained only on SUMO. All German data: trained on these datasets. Improved model: the new signals plus the FSM "
        "experts, trained only on SUMO; highway expert for highD and exiD, urban expert for the other three ({highD}, {exiD}, "
        "{inD}, {rounD}, {uniD}).\n\nIF ASKED: Is this aggressiveness? No, rule breaking is a stand-in; these datasets have no "
        "real labels. inD and uniD have only 17 and 5 violators, too few to trust.")

if __name__ == "__main__":
    main(sys.argv[1])
