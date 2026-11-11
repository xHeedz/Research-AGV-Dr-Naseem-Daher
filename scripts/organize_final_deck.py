"""
Organizes Hadi's last edited deck (Keynote export): slide numbers, one label style, wording that matches what is left on the
slide, speaker notes. No slides or content added.

    python scripts/organize_final_deck.py <exported.pptx>

Writes ../26-10-2026/Progress Presentation FINAL ORGANIZED 2.pptx and Speaker Notes FINAL.pdf / .html
"""
import html
import os
import re
import subprocess
import sys

from pptx import Presentation
from pptx.util import Inches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polish_final_deck import CHROME, must, walk  # noqa: E402
from build_long_deck import FIG_DIR, OUT_DIR  # noqa: E402

OUT = os.path.join(OUT_DIR, "Progress Presentation FINAL ORGANIZED 2.pptx")
NUM = re.compile(r"\s*\d+ / \d+\s*")


def by_title(prs, text):
    return next(s for s in prs.slides if heading(s) == text)


def drop_direct_note(s):
    n = s.notes_slide.notes_text_frame
    n.text = n.text.split("\n\nIF ASKED: What is the 'direct' row?")[0].rstrip()


def remove_nll(prs):
    s = by_title(prs, "No cut-offs: a mean and a spread")
    table = next(sh for sh in s.shapes if getattr(sh, "has_table", False) and sh.has_table).table
    row = next(r for r in table.rows if r.cells[0].text.startswith("direct"))
    height = sum(r.height for r in table.rows)
    row._tr.getparent().remove(row._tr)
    for r in table.rows:
        r.height = int(height / len(table.rows))
    pic = max((sh for sh in s.shapes if sh.shape_type == 13), key=lambda sh: sh.width)   # the figure, not the crest
    x, y, w, h = pic.left, pic.top, pic.width, pic.height
    pic._element.getparent().remove(pic._element)
    s.shapes.add_picture(os.path.join(FIG_DIR, "pres_gaussian.png"), x, y, w, h)
    label = next(sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.startswith("NLL ="))
    y0 = label.top
    label._element.getparent().remove(label._element)
    for sh in list(s.shapes):                                       # its dot; the bullet below moves up one step
        if sh.shape_type == 1 and abs(sh.top - y0) < Inches(0.2) and sh.width < Inches(0.2):
            sh._element.getparent().remove(sh._element)
    for sh in s.shapes:
        if y0 + Inches(0.2) < sh.top < Inches(6.5) and sh.left > Inches(8.9):
            sh.top = sh.top - Inches(0.55)
    drop_direct_note(s)
    drop_direct_note(by_title(prs, "A new action space: from buttons to two numbers"))


def main(src):
    prs = Presentation(src)
    slides = list(prs.slides)
    total = len(slides)
    for i, s in enumerate(slides, 1):
        for sh in walk(s.shapes):
            if sh.has_text_frame and NUM.fullmatch(sh.text_frame.text or ""):
                runs = [r for p in sh.text_frame.paragraphs for r in p.runs]
                runs[0].text = f"{i} / {total}"
                for r in runs[1:]:
                    r.text = ""
    remove_nll(prs)
    must(by_title(prs, "Three experts switched by a state machine"), "SCENARIO EXPERTS - In Preparation for the German Dataset",
         "SCENARIO EXPERTS  ·  IN PREPARATION FOR THE GERMAN DATASET")
    real = by_title(prs, "On real German data: highD, exiD, inD, rounD, uniD")
    must(real, "no agent beats the best baseline; both baselines already see the rule in the first half (the gap)",
         "no agent beats the formula: it already sees the rule in the first half (the gap)")
    for sh in real.shapes:                       # last bullet and its dot: same spacing as the others
        if Inches(6.0) < sh.top < Inches(6.3):
            sh.top = sh.top - Inches(0.05)
    n = real.notes_slide.notes_text_frame
    n.text = n.text.replace("No agent beats the best simple baseline on any dataset. Both baselines already see the rule in the first "
                            "half, through the gap, so they are hard to beat here.",
                            "No agent beats the formula on any dataset. The formula already sees the rule in the first half, through "
                            "the gap, so it is hard to beat here.")
    assert "beats the formula" in n.text
    prs.save(OUT)
    print("written", OUT, total, "slides")
    write_notes(prs)


def heading(s):
    for sh in s.shapes:
        if sh.has_text_frame and abs(sh.top - Inches(0.72)) < Inches(0.25) and sh.text_frame.text.strip():
            return sh.text_frame.text
    return "Title" if any(sh.has_text_frame for sh in s.shapes) else "Video"


def write_notes(prs):
    css = ("body{font-family:Helvetica,Arial,sans-serif;font-size:11.5pt;line-height:1.45;color:#231a1c;max-width:720px;margin:28px auto}"
           "h1{font-size:18pt;color:#7a1f2b}.slide{border-top:1px solid #e9e2e3;padding:10px 0 6px;page-break-inside:avoid}"
           ".n{color:#7a1f2b;font-weight:bold;font-size:10pt}.say{background:#fbf3f4;border-left:3px solid #7a1f2b;padding:6px 10px;margin:4px 0;white-space:pre-wrap}")
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Speaker Notes</title><style>{css}</style></head><body>",
             "<h1>speaker notes: progress presentation</h1>"]
    for i, s in enumerate(prs.slides, 1):
        note = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        parts.append(f"<div class='slide'><div class='n'>SLIDE {i}: {html.escape(heading(s))}</div><div class='say'>{html.escape(note)}</div></div>")
    parts.append("</body></html>")
    out = os.path.join(OUT_DIR, "Speaker Notes FINAL.html")
    open(out, "w").write("\n".join(parts))
    if os.path.exists(CHROME):
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.join(OUT_DIR, 'Speaker Notes FINAL.pdf')}", "file://" + out], check=True, capture_output=True)
        print("written notes")


if __name__ == "__main__":
    main(sys.argv[1])
