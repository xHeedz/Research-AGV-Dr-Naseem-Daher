"""
Final presentation, December 2026, in the original project style (white slides, maroon label above a serif title, AUB
crest, maroon title slide), kept plain: no filled boxes or cards on content slides, few tables, diagrams in
outline, all text dark or maroon. 20 slides, speaker notes on every slide.

    python scripts/build_final_deck_december.py OUT.pptx

Figures, equation images and clips: scripts/vipp301_docs/deck_assets/ (clips from scripts/randomized_clips.py and
scripts/vipp301_docs/render_clips.py). Theme, crest and logo: VIPP 201A Session Results.pptx.
"""
import os
import sys
import tempfile
import zipfile

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
ASSETS = os.path.join(HERE, "vipp301_docs", "deck_assets")
SRC = os.path.abspath(os.path.join(ROOT, "..", "28:9:2026", "Presentation", "VIPP 201A Session Results.pptx"))

MAROON, DEEP, INK, LINE, WHITE, PINK = "7A1F2B", "4E0F1A", "222222", "D9C9CC", "FFFFFF", "E8C9CE"
TERM = ["7A1F2B", "D9808E", "555555", "999999"]          # speed, acceleration, gap, lane (as in the figures)
HEAD, BODY = "Georgia", "Arial"
SW, SH, MX = 13.333, 7.5, 0.6
MAIN = 20


def rgb(h):
    return RGBColor.from_string(h)


def tb(s, x, y, w, h, paras, size=15, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
       font=BODY, space=4):
    """paras: str or list of paragraphs; a paragraph is a str or a list of (text, options)"""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = paras if isinstance(paras, list) else [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if i:
            p.space_before = Pt(space)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size = o.get("font", font), Pt(o.get("size", size))
            f.bold, f.italic = o.get("bold", bold), o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return box


def label(s, x, y, w, text, size=15):
    """maroon section heading"""
    return tb(s, x, y, w, 0.35, [[(text, {"bold": True, "size": size, "color": MAROON})]])


def rule(s, x1, y1, x2, y2, color=LINE, width=0.75):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    return c


def obox(s, x, y, w, h, lines, size=14, color=INK, line=MAROON):
    """box in outline only; first line bold"""
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.background()
    r.line.color.rgb = rgb(line)
    r.line.width = Pt(1.25)
    r.shadow.inherit = False
    tf = r.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, t in enumerate(lines.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        rr = p.add_run()
        rr.text = t
        rr.font.name, rr.font.size, rr.font.bold = BODY, Pt(size if i == 0 else size - 2), i == 0
        rr.font.color.rgb = rgb(color)
    return r


def arrow(s, x1, y1, x2, y2, color=MAROON, width=1.75):
    c = rule(s, x1, y1, x2, y2, color, width)
    c.line._get_or_add_ln().append(etree.fromstring(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    return c


def lines(s, x, y, w, items, size=15, step=0.5, color=INK):
    """short lines, each after a small maroon dot"""
    for i, t in enumerate(items):
        yy = y + i * step
        d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(yy + size / 135.0), Inches(0.09), Inches(0.09))
        d.fill.solid()
        d.fill.fore_color.rgb = rgb(MAROON)
        d.line.fill.background()
        tb(s, x + 0.24, yy, w - 0.24, step, t, size=size, color=color)


def pic(s, name, x, y, w=None, h=None):
    path = os.path.join(ASSETS, name)
    iw, ih = Image.open(path).size
    if w is not None and h is not None:
        if w / h > iw / ih:
            w = h * iw / ih
        else:
            h = w * ih / iw
    elif w is not None:
        h = w * ih / iw
    else:
        w = h * iw / ih
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    return w, h


def _cell_lines(c, top=None, bottom=None, fill=None):
    """no side lines; top/bottom = (colour, width pt) or None; fill = colour or None"""
    tcPr = c._tc.get_or_add_tcPr()
    for ch in list(tcPr):
        tcPr.remove(ch)
    for tag, spec in (("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom)):
        ln = etree.SubElement(tcPr, qn(tag), w=str(int((spec[1] if spec else 0) * 12700)))
        if spec:
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr"), val=spec[0])
        else:
            etree.SubElement(ln, qn("a:noFill"))
    if fill:
        sf = etree.SubElement(tcPr, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=fill)
    else:
        etree.SubElement(tcPr, qn("a:noFill"))


def table(s, x, y, w, h, rows, col_w, size=13, left_cols=(0,), bold_first=True, color_fn=None, bold_fn=None):
    """table: maroon header row with white text, white rows with thin rules between them, no vertical lines"""
    nr, nc = len(rows), len(rows[0])
    t = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h)).table
    tbl = t._tbl
    for a in ("firstRow", "bandRow"):
        tbl.tblPr.set(a, "0")
    st = tbl.tblPr.find(qn("a:tableStyleId"))
    if st is not None:
        st.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # no style, no grid
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(h / nr)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
            c.text_frame.word_wrap = True
            r = p.add_run()
            r.text = str(val)
            head = i == 0
            col = WHITE if head else ((color_fn(i, j) if color_fn else None) or INK)
            r.font.name, r.font.size = BODY, Pt(size)
            r.font.bold = head or (j == 0 and bold_first) or bool(bold_fn and bold_fn(i, j))
            r.font.color.rgb = rgb(col)
            _cell_lines(c, top=None, bottom=(MAROON, 1.25) if i == nr - 1 else None if head else ("E6DDDE", 0.75),
                        fill=MAROON if head else None)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
    return t


def new(prs, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[0])
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(DEEP if dark else WHITE)
    return s


def head(s, kicker, title, n, crest, size=28):
    tb(s, MX, 0.4, 10.5, 0.3, kicker.upper(), size=11, color=MAROON, bold=True)
    tb(s, MX, 0.7, 11.4, 0.7, [[(title, {"font": HEAD, "size": size, "color": INK})]])
    s.shapes.add_picture(crest, Inches(SW - MX - 0.42), Inches(0.4), Inches(0.42))
    tb(s, SW - MX - 1.2, SH - 0.42, 1.2, 0.25, f"{n} / {MAIN}", size=10, color=MAROON, bold=True,
       align=PP_ALIGN.RIGHT)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


MOVIES = {}          # slide id -> [(shape id, duration ms)]


def movie(s, name, x, y, w=None, h=None):
    """an MP4 clip that starts with the slide and loops; poster = the clip's poster frame"""
    path = os.path.join(ASSETS, "clips", name + ".mp4")
    poster = os.path.join(ASSETS, "clips", name + "_poster.png")
    iw, ih = Image.open(poster).size
    if w is not None and h is not None:
        if w / h > iw / ih:
            w = h * iw / ih
        else:
            h = w * ih / iw
    elif w is not None:
        h = w * ih / iw
    else:
        w = h * iw / ih
    shp = s.shapes.add_movie(path, Inches(x), Inches(y), Inches(w), Inches(h), poster_frame_image=poster,
                             mime_type="video/mp4")
    import subprocess
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True).stdout.strip() or 12)
    MOVIES.setdefault(s.slide_id, []).append((shp.shape_id, int(dur * 1000)))
    return w, h


P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def autoplay_xml(movies):
    nid = [2]

    def n():
        nid[0] += 1
        return nid[0]
    effects = ""
    for k, (sid, dur) in enumerate(movies):
        effects += (f'<p:par><p:cTn id="{n()}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" '
                    f'nodeType="{"afterEffect" if k == 0 else "withEffect"}"><p:stCondLst><p:cond delay="0"/>'
                    f'</p:stCondLst><p:childTnLst><p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr>'
                    f'<p:cTn id="{n()}" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl>'
                    f'</p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
    a, b = n(), n()
    seq = (f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
           f'<p:par><p:cTn id="{a}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
           f'<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
           f'<p:par><p:cTn id="{b}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
           f'{effects}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>'
           f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
           f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst>'
           f'</p:seq>')
    media = "".join(f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{n()}" repeatCount="indefinite" fill="hold" '
                    f'display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl>'
                    f'<p:spTgt spid="{sid}"/></p:tgtEl></p:cMediaNode></p:video>' for sid, _ in movies)
    return etree.fromstring(f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" '
                            f'restart="never" nodeType="tmRoot"><p:childTnLst>{seq}{media}</p:childTnLst></p:cTn>'
                            f'</p:par></p:tnLst></p:timing>')


def transition(s):
    """fade transition, then (for slides with clips) the timing that starts every clip with the slide"""
    sld = s._element
    for old in sld.findall(qn("p:timing")) + sld.findall(qn("p:transition")):
        sld.remove(old)
    ext = sld.find(qn("p:extLst"))
    tr = etree.Element(qn("p:transition"), spd="med")
    etree.SubElement(tr, qn("p:fade"))
    items = [tr] + ([autoplay_xml(MOVIES[s.slide_id])] if s.slide_id in MOVIES else [])
    for el in items:
        if ext is not None:
            ext.addprevious(el)
        else:
            sld.append(el)


P1, P2, P3, P4, P5 = ("Part 1  ·  The problem and the semester", "Part 2  ·  The index",
                      "Part 3  ·  The agent and the surrounding cars", "Part 4  ·  Transfer to other countries",
                      "Part 5  ·  Proof and discussion")


# ── slides ──────────────────────────────────────────────────────────────────
def s01_title(prs, crest, logo):
    s = new(prs, dark=True)
    s.shapes.add_picture(logo, Inches(MX), Inches(0.55), Inches(3.0))
    tb(s, MX, 2.15, 11, 0.4, "VIPP 301A  ·  FINAL PRESENTATION", size=13, color=PINK, bold=True)
    tb(s, MX, 2.6, 12, 1.6, [[("A Reliable, Explainable Driver Aggressiveness Index", {"font": HEAD, "size": 44,
                                                                                        "color": WHITE})]])
    tb(s, MX, 4.25, 12, 0.5, [[("from simulation to real roads in the US, Germany and India",
                                {"size": 20, "color": PINK})]])
    tb(s, MX, 5.95, 12, 0.9, [[("Hadi Al Shmaissani", {"bold": True, "color": WHITE, "size": 17})],
                              [("Supervisor: Dr. Naseem Daher  ·  Department of Electrical and Computer Engineering  ·  "
                                "American University of Beirut  ·  December 2026", {"color": PINK, "size": 13})]])
    notes(s, '• This project spent two semesters on one question: can a car tell, from its own signals, whether the person driving it is aggressive?\n• Reliable means it is checked against real drivers whose label is known, and against the method already in use. Explainable means every score can be split into the parts that caused it.\n• It starts in simulation and ends on real roads in the US, Germany and India.\n• First, a look at what aggressive driving looks like on a real road.')
    return s


def s02_motivation(prs, crest, logo):
    s = new(prs)
    head(s, P1, "Same Driver, Same Motorway: Which Trip Is Aggressive?", 2, crest)
    w, h = movie(s, "motivation_dashcam", MX, 1.5, w=SW - 2 * MX)
    y = 1.5 + h + 0.22
    tb(s, MX, y, SW - 2 * MX, 0.6, [[("Can a car tell this on its own, from four signals it measures?",
                                      {"font": HEAD, "size": 22, "color": MAROON})]])
    reqs = [("Accurate", "at least as good as DriveSafe on real labelled drivers"),
            ("Explainable", "every flag traced to a named, physical term"),
            ("Transferable", "carried to the US, Germany and India, without labels there")]
    cw = (SW - 2 * MX) / 3
    for i, (a, b) in enumerate(reqs):
        tb(s, MX + i * cw, y + 0.72, cw - 0.3, 0.8, [[(a, {"bold": True, "size": 15, "color": INK})],
                                                    [(b, {"size": 13.5})]], space=2)
    tb(s, MX, SH - 0.42, 8, 0.25, "Footage: UAH-DriveSet (Romera et al., 2016)", size=10)
    notes(s, '• This is real dashcam footage from UAH-DriveSet. Six drivers drove the same roads once normally and once aggressively, with a phone on the windscreen recording everything.\n• Both videos show the same driver on the same motorway, and Trip B, on the right, is the aggressive one.\n• The box under each video shows the speed, the gap to the car in front in metres, and the index, the score from 0 to 100.\n• The coloured bar shows where the score comes from: red is speed, pink is acceleration, grey is the gap, and white is lane offset, which is how far the car sits from the centre of its lane.\n• Trip B follows much closer at a higher speed, so the red and grey parts grow and the index climbs to around 50. Trip A keeps a big gap and stays in the 20s.\n• A person sees the difference straight away. The question in red is whether a car can see it too, using only four signals it already measures.\n• That comes with three requirements, shown at the bottom.\n   ◦ It has to be accurate, at least as good as DriveSafe on real drivers whose label is known. DriveSafe is the phone app that recorded these trips and gives its own score, so it is the method to beat.\n   ◦ It has to be explainable, so every flag can be traced to a named physical term, like "flagged because of the gap".\n   ◦ And it has to carry over to the US, Germany and India, where nobody has labelled the drivers.\n• Here is how the talk is organised.')
    return s


def s03_contents(prs, crest, logo):
    s = new(prs)
    head(s, "Overview", "Contents", 3, crest)
    parts = [("The problem and the semester", "the question, key terms, the work done, the agents built", "2 to 6"),
             ("The index", "shapes, AI_opt, against DriveSafe, ablation and the four signals", "7 to 10"),
             ("The agent and the surrounding cars", "watch or label, reward questions, rating the cars around",
              "11 to 13"),
             ("Transfer to other countries", "US to Germany, what broke and how it was fixed, India", "14 to 15"),
             ("Proof and discussion", "random clips, explainability, index and agent, limits and conclusion",
              "16 to 20")]
    for i, (t, d, r) in enumerate(parts):
        y = 1.75 + i * 0.98
        tb(s, MX, y, 0.6, 0.6, [[(str(i + 1), {"font": HEAD, "size": 28, "color": MAROON})]])
        tb(s, MX + 0.75, y + 0.02, 4.6, 0.4, [[(t, {"bold": True, "size": 18})]])
        tb(s, MX + 0.75, y + 0.42, 9.0, 0.4, d, size=14)
        tb(s, SW - MX - 1.8, y + 0.1, 1.8, 0.4, [[("slides " + r, {"bold": True, "color": MAROON, "size": 14})]],
           align=PP_ALIGN.RIGHT)
        if i < 4:
            rule(s, MX, y + 0.88, SW - MX, y + 0.88)
    notes(s, '• The talk has five parts.\n• First, the problem, the key terms, what was done this semester and the agents that were built.\n• Second, the index itself: the shape of each term, AI_opt, the comparison with DriveSafe, and an ablation, which means removing one part at a time to see how much each one matters.\n• Third, the agent that decides when it has seen enough, two questions about its reward, and how the car rates the cars around it.\n• Fourth, carrying the model from the US to Germany and then India.\n• And fifth, the proof: random clips, explainability, the index and the agent side by side, and the conclusion.\n• Before that, a few terms that come up on almost every slide.')
    return s


def s04_terms(prs, crest, logo):
    s = new(prs)
    head(s, P1, "Key Terms", 4, crest)
    left = [["Term", "Meaning"],
            ["Aggressiveness Index", "0 to 100 from four terms: speed, acceleration, gap, lane offset"],
            ["Label", "the stored answer; on UAH the instruction given to the driver"],
            ["Balanced accuracy", "mean of aggressive caught and normal left alone; 50% is guessing"],
            ["AUC", "chance an aggressive driver scores above a normal one; 0.5 is guessing"],
            ["Cut off", "the score above which a driver is called aggressive"],
            ["Driver held out", "fit on five UAH drivers, test on the sixth, for all six"],
            ["Headway, TTC", "seconds to the car ahead at the current / the closing speed"]]
    right = [["Term", "Meaning"],
             ["AI_opt", "index terms, 5 min memory and DriveSafe's cues, weights fitted"],
             ["DriveSafe", "the app that recorded and scored UAH: the established method"],
             ["KAN", "network that learns one curve per input; chose each term's shape"],
             ["PPO agent", "RL agent that chooses each second: keep watching or label"],
             ["Episode", "one driver, watched from a random second until a label or 60 s"],
             ["Planted driver", "simulated driver with a type the model never sees"],
             ["L0 to L3", "new country: unchanged, local scaling, local cut off, refit"]]
    for x, rows in ((MX, left), (6.82, right)):
        for k, (term, meaning) in enumerate(rows[1:]):
            y = 1.62 + k * 0.6
            tb(s, x, y, 1.9, 0.55, [[(term, {"bold": True, "size": 13.5, "color": MAROON})]])
            tb(s, x + 1.95, y, 3.95, 0.55, meaning, size=13)
    rule(s, MX, 5.92, SW - MX, 5.92)
    pic(s, "eq_ba.png", MX, 6.1, h=0.62)
    pic(s, "eq_auc.png", 7.3, 6.22, h=0.36)
    notes(s, '• Two of these terms carry every result in the talk: balanced accuracy and AUC.\n• Balanced accuracy is the average of two things: the share of aggressive drivers that get caught, and the share of normal drivers that are correctly left alone. Guessing gives 50%.\n   ◦ That is the formula at the bottom left. TP are aggressive drivers caught, FN aggressive drivers missed, TN normal drivers left alone and FP normal drivers wrongly flagged.\n   ◦ For example, catching 90% of the aggressive drivers and leaving 80% of the normal ones alone gives 85%.\n• AUC answers a simpler question: take one aggressive and one normal driver at random, and see how often the aggressive one gets the higher score. Guessing gives 0.5 and perfect is 1. That is the formula at the bottom right.\n• Plain accuracy is not used, because with only 20% aggressive drivers a model that always says "normal" already scores 80%.\n• The other terms on the slide are simpler.\n   ◦ The label is the stored answer for each driver; on UAH it is the instruction the driver was given.\n   ◦ The cut off is the score above which a driver is called aggressive.\n   ◦ Driver held out means the model is fitted on five UAH drivers and tested on the sixth, and this is repeated until every driver has been tested once.\n   ◦ Headway is the time it would take to reach the car ahead at the current speed, so 30 metres at 108 km/h is one second. TTC, time to collision, is the time until a crash if nothing changes, so it uses how fast the gap is closing.\n   ◦ AI_opt is the full index with a memory and DriveSafe\'s cues, on slide 8. The KAN is a network that learns one curve per input, on slide 7.\n   ◦ The PPO agent learns by trial and error from rewards, and every second it chooses between watching longer and giving a label. An episode is one driver, watched from a random second until a label or 60 seconds.\n   ◦ A planted driver is a simulated driver whose type is set in the simulator but hidden from the model.\n   ◦ L0 to L3 are the four steps for adapting to a new country, on slide 15.\n• With that, what was done this semester.')
    return s


def s05_semester(prs, crest, logo):
    s = new(prs)
    head(s, P1, "This Semester: What Was Done", 5, crest)
    months = [("SEPTEMBER", "Real drivers", ["UAH, NGSIM (US)", "99% of US cars flagged:", "noise and jams"]),
              ("OCTOBER", "Verify, rebuild", ["3 bugs fixed, one formula", "planted drivers, German data",
                                             "agent rebuilt, KAN shapes"]),
              ("NOVEMBER", "Compete, transfer", ["AI_opt against DriveSafe", "US to Germany",
                                                "reward hacking fixed"]),
              ("DECEMBER", "Choose, prove", ["v² from 72 shape sets", "US to Germany to India",
                                            "signal study, random clips"])]
    cw = (SW - 2 * MX) / 4
    for i, (m, t, items) in enumerate(months):
        x = MX + i * cw
        tb(s, x, 1.65, cw - 0.25, 0.3, m, size=12, bold=True, color=MAROON)
        tb(s, x, 1.98, cw - 0.25, 0.4, [[(t, {"bold": True, "size": 17})]])
        tb(s, x, 2.5, cw - 0.25, 1.4, items, size=14, space=5)
        if i:
            rule(s, x - 0.15, 1.7, x - 0.15, 3.85)
    rule(s, MX, 4.2, SW - MX, 4.2, color=MAROON, width=1.0)
    label(s, MX, 4.4, 8, "What was chosen, and why", size=16)
    chosen = [("Index: AI_opt", "91.7%, level with DriveSafe; every input has a meaning"),
              ("Agent: one PPO", "84.7% after 17 s; three road experts were no better"),
              ("Transfer: relative inputs, local cut off", "9 of 10 roads above 90%, no new model per country")]
    for i, (a, b) in enumerate(chosen):
        tb(s, MX + i * (SW - 2 * MX) / 3, 4.9, (SW - 2 * MX) / 3 - 0.3, 1.2,
           [[(a, {"bold": True, "size": 15, "color": MAROON})], [(b, {"size": 14})]], space=3)
    notes(s, '• The semester went in four steps, one per month.\n• In September the index had only ever been tested in simulation, so it was run on real drivers for the first time: UAH, and NGSIM from the US. NGSIM is a US government data set in which cameras on tall buildings filmed every car on the US-101 freeway in Los Angeles.\n• It flagged 99% of the US cars as aggressive, for two reasons.\n   ◦ Acceleration was computed from the video positions ten times a second, so tiny position errors turned into big fake accelerations. Computing it once per second, the same way as UAH, fixed that.\n   ◦ Most of the US data is jams, where every gap is short and everyone looks like a tailgater. Comparing each car with the traffic around it fixed that.\n• In October every number was checked by hand, German data was added (highD, drone video of German motorways), the RL agent was rebuilt, and the KAN was used to choose the shapes.\n• In November AI_opt was built and compared with DriveSafe, the model was carried to Germany, and the agent was caught reward hacking, which slide 11 explains.\n• In December the model went to India, the four signals were put to the test, time over the limit and jerk were added to the index, and random drivers were replayed as clips.\n• The bottom row is what was kept.\n   ◦ AI_opt as the index: 91.7%, level with DriveSafe, and every input means something physical.\n   ◦ One PPO agent: 84.7% after 17 seconds, since three specialised road agents did no better.\n   ◦ For transfer, inputs measured relative to local traffic with a local cut off: 9 of 10 roads above 90%, without building a new model for each country.\n• Next, all the agents that were built and why only one was kept.')
    return s


def s06_agents(prs, crest, logo):
    s = new(prs)
    head(s, P1, "The Agents Built, and Why One Was Kept", 6, crest)
    tb(s, MX, 1.5, SW - 2 * MX, 0.62,
       [[("Episode: ", {"bold": True, "size": 13.5, "color": MAROON}),
         ("one driver, from a random second until a label or 60 s.    ", {"size": 13.5}),
         ("Step: ", {"bold": True, "size": 13.5, "color": MAROON}), ("one decision, covers about 1 s.    ", {"size": 13.5}),
         ("PPO: ", {"bold": True, "size": 13.5, "color": MAROON}),
         ("4,096 steps, then 10 epochs; 1 M steps = 244 updates = 30,000 to 60,000 episodes, 2.6 min.",
          {"size": 13.5})]])
    rows = [["Agent (month)", "What it learns", "Training", "Best result", "Decision"],
            ["Weight agent (Sep)", "4 weights and a cut off per road (supervised)", "600 epochs", "82.7% after 30 s",
             "replaced by AI_opt"],
            ["First PPO (Oct)", "when to stop watching, which label", "300 k steps", "77.6% after 9 s",
             "two faults fixed"],
            ["DQN (Oct)", "same task, value based", "200 k to 1 M steps", "69 to 72%", "no gain"],
            ["Inverse RL (Oct)", "each driver's own reward", "1.78 M decisions", "AUC 0.71 (index 0.82)",
             "not used"],
            ["Road experts (Oct)", "one PPO per road, switched by road", "3 × 1 M steps", "80.1% (one: 79.7%)",
             "one kept"],
            ["Gaussian agent (Nov)", "a mean and a spread, not a label", "1 M steps", "AUC 0.88 = direct fit",
             "gain not from RL"],
            ["Final PPO (Dec)", "watch or label; danger raises the cost of waiting", "1 M steps",
             "84.7 ± 0.8% after 17 s", "chosen"]]
    table(s, MX, 2.2, SW - 2 * MX, 3.5, rows, [2.4, 3.85, 2.05, 2.15, 1.68], size=12.5, left_cols=(0, 1),
          color_fn=lambda i, j: MAROON if i == 7 else None, bold_fn=lambda i, j: i == 7)
    pic(s, "eq_ppo.png", MX, 6.35, h=0.4)
    tb(s, 6.9, 6.32, SW - MX - 6.9, 0.5, "Longer training, DQN and reward variants did not move the accuracy; only "
                                         "new information in the state did.", size=13)
    notes(s, "• Seven agents were built over the semester, and one was kept.\n• The line at the top explains how they train.\n   ◦ An episode is one driver, watched from a random second until the agent gives a label or 60 seconds pass. A step is one decision, about one second of driving.\n   ◦ PPO collects 4,096 steps, then goes over them ten times to improve itself. Each pass is an epoch, and one round of collecting and improving is one update.\n   ◦ A million steps is 244 updates, or 30,000 to 60,000 episodes depending on how long the agent watches, and it takes 2.6 minutes on a laptop.\n• Going down the table:\n   ◦ The weight agent from September learned four weights and a cut off for each road type, straight from the labels. That is supervised learning, with no reward, so it was not really an agent. 600 epochs means 600 passes over the data. It reached 82.7% from 30 seconds of driving, and AI_opt replaced it.\n   ◦ The first PPO learned when to stop watching and which label to give. It reached 77.6%, but it decided after only 9 seconds because of two faults. The discount counted later rewards a little less at every step, so waiting looked expensive and the agent rushed; it was set to 1. And the untrained agent labelled straight away, so it never learned to wait; it now starts with a 95% chance of waiting.\n   ◦ DQN does the same task with a different RL method. Value based means it learns a score for each action, how good waiting is and how good labelling is, and picks the best one. It got 69 to 72%, no better.\n   ◦ Inverse RL works the other way round. Instead of being given a reward, it works out the reward each driver seems to follow, such as their preferred speed and headway, and scores how far that is from normal. It learned from 1.78 million driver decisions but reached an AUC of only 0.71, against 0.82 for the index, because the three driver types came out with almost the same preferred headway: 2.51, 2.55 and 2.62 seconds.\n   ◦ Road experts means one PPO for each road type, with a switch that picks the right one. They reached 80.1% against 79.7% for a single agent, 0.4 points for three times the training, so one agent was kept.\n   ◦ The Gaussian agent gives a score plus how sure it is, a mean and a spread, instead of a plain yes or no. Its AUC of 0.88 was the same as fitting the weights directly without any RL, so the gain came from the output, not from RL.\n   ◦ The final PPO watches or labels, and waiting costs more when the situation is dangerous. It reaches 84.7% after 17 seconds on average, plus or minus 0.8 across three training runs, and it is the one that was kept.\n• The formula at the bottom left is how PPO improves itself.\n   ◦ A, the advantage, says how much better an action turned out than usual. ρ, the ratio, says how much more likely the new version of the agent makes that action than the old version did.\n   ◦ The clip keeps ρ between 0.8 and 1.2, because ε is 0.2, and the min takes the more careful of the two. E is the average over all the collected steps.\n   ◦ Put simply, good actions become more likely and bad ones less likely, but by at most 20% per update, so training stays stable.\n• The sentence on the right is the main lesson. Longer training, DQN and different rewards changed nothing. What helped was new information in the state, meaning new inputs the agent sees every second, like the memory and DriveSafe's cues.\n• Now the index, starting with the shape of each term.")
    return s


def s07_shapes(prs, crest, logo):
    s = new(prs)
    head(s, P2, "The Shape of Each Term: Learned, Then Chosen", 7, crest)
    pic(s, "kan_shapes.png", MX, 1.65, w=6.4, h=4.8)
    label(s, 7.4, 1.7, 5.3, "A KAN learns one curve per signal")
    tb(s, 7.4, 2.1, 5.3, 0.7, "Real drivers bend speed like v³, simulation like v².", size=14.5)
    label(s, 7.4, 2.95, 5.3, "72 combinations tested together")
    tb(s, 7.4, 3.35, 5.3, 0.7, "v² and g² win on all four tests; all top 8 use them.", size=14.5)
    label(s, 7.4, 4.2, 5.3, "v² is physical")
    tb(s, 7.4, 4.6, 5.3, 0.7, "braking distance and kinetic energy grow with v².", size=14.5)
    pic(s, "eq_final.png", 7.4, 5.5, w=5.3)
    notes(s, "• The KAN suggested what shape each term should have, and testing every combination settled on v squared and gap squared.\n• The chart shows the speed curve the KAN learned, scaled from 0 to 1. Speed runs along the bottom, and the height is how much that speed adds to the score.\n   ◦ The maroon line is the real UAH drivers. It stays flat until about 80 km/h and then climbs steeply, like v cubed, so below 80 speed hardly matters and above it, it counts quickly.\n   ◦ The grey line is the simulated SUMO drivers. It rises smoothly, close to v squared, which is the dotted line.\n• A KAN learns one curve per input instead of a fixed weight, so the shape can be read straight off it.\n• Because the real and simulated drivers disagreed, every combination was tested together: four speed shapes, three for acceleration, two for the gap and three for lane offset, which makes 72 formulas.\n   ◦ Each one had its weights fitted again and was tested four ways: unseen UAH drivers, aggressive against normal in SUMO, normal against conservative in SUMO, and German highD.\n   ◦ The best result for each speed shape was 0.845 for v, 0.850 for v squared and 0.843 for v cubed, and all of the top eight use v squared and gap squared.\n• v squared also makes physical sense. Braking distance is v squared over 2b, where b is how hard the car brakes, and kinetic energy is half m v squared, so twice the speed means four times the braking distance.\n• The final formula is at the bottom.\n   ◦ The hats mean each signal is scaled from 0 to 1: speed divided by 150 km/h, acceleration by 5 m/s², closeness to the car ahead from 0 when far to 1 when touching, and lane offset divided by 1.5 metres.\n   ◦ The weights 0.35, 0.15, 0.40 and 0.10 say how much each term counts. They add up to 1, so the index runs from 0 to 100.\n   ◦ For example, at 120 km/h the speed term is 0.8 squared, 0.64, so speed alone adds about 22 points.\n   ◦ When a term cannot be measured, for instance when there is no car ahead, it is left out and the other weights are scaled up.\n• With the shapes fixed, the next step adds memory and DriveSafe's cues, and that gives AI_opt.")
    return s


def s08_aiopt(prs, crest, logo):
    s = new(prs)
    head(s, P2, "AI_opt: The Optimized Index", 8, crest)
    pic(s, "eq_aiopt.png", 2.4, 1.6, w=8.5)
    rows = [("eq_window.png", 0.62, "index terms over the last minute: speed², acceleration, closeness², lane offset"),
            ("eq_memory.png", 0.82, "memory: index score of a 5 min weighted average"),
            ("eq_cues.png", 0.36, "DriveSafe cues: time over 15% of the limit, headway under 0.5 s, harsh brakes, "
                                  "harsh accelerations"),
            ("eq_sigma.png", 0.5, "β, γ learned by logistic regression, one driver held out at a time")]
    y = 2.9
    for img, h, t in rows:
        pic(s, img, 0.75, y + (0.85 - h) / 2, h=h)
        tb(s, 4.6, y, 8.1, 0.85, t, size=15, anchor=MSO_ANCHOR.MIDDLE)
        y += 0.92
        rule(s, MX, y - 0.04, SW - MX, y - 0.04)
    notes(s, "• AI_opt is the final form of the index. It combines the four terms, a memory and DriveSafe's cues, and gives the probability that the driver is aggressive.\n• In the formula at the top, z is a weighted sum of all the inputs. The βs and γs are the weights, β₀ is a constant, and t is the current second. σ then turns z into a number between 0 and 1.\n• Each row underneath explains one part.\n   ◦ x̄ is each of the four index terms averaged over the last 60 seconds; τ just runs over those seconds.\n   ◦ S̃ is the memory, the index score of a weighted average of everything driven so far. The e to the minus (t minus τ) over 300 makes recent seconds count most. 300 seconds is 5 minutes, so a second from 5 minutes ago counts 37% as much as one from now, and from 10 minutes ago 14%. It remembers how the person has been driving, not only the last minute.\n   ◦ c₁ to c₄ are DriveSafe's four cues: how much of the minute is spent more than 15% over the limit (110 in a 90 zone is 22% over), how much with a headway under half a second, the harsh brakes (harder than 0.19 g, about 1.9 m/s²) and the harsh accelerations (harder than 0.12 g).\n   ◦ σ of z is the sigmoid, 1 over 1 plus e to the minus z. A z of 0 gives 0.5, 2 gives 0.88 and minus 2 gives 0.12, so the output reads as a probability: 0.88 means 88% likely to be aggressive.\n• The weights are learned by logistic regression. The computer keeps the weights that push the output close to 1 on aggressive trips and close to 0 on normal ones, fitting on five drivers and testing on the sixth, six times over.\n• So how does it compare with the method already in use?")
    return s


def s09_sota(prs, crest, logo):
    s = new(prs)
    head(s, P2, "Against the State of the Art: Level with DriveSafe", 9, crest)
    pic(s, "roc.png", MX, 1.55, w=6.2, h=5.1)
    items = [("DriveSafe", "the app that recorded and scored the UAH trips; same 60 s windows, same held-out "
                           "drivers"),
             ("Balanced accuracy", "DriveSafe 89.2%, AI_opt 91.7%"),
             ("Whole trip", "DriveSafe 95.7%: it remembers more")]
    for i, (a, b) in enumerate(items):
        label(s, 7.3, 1.75 + i * 1.2, 5.4, a, size=15)
        tb(s, 7.3, 2.13 + i * 1.2, 5.4, 0.8, b, size=14.5)
    rule(s, 7.3, 5.45, SW - MX, 5.45)
    pic(s, "eq_ci.png", 7.3, 5.7, w=5.4)
    notes(s, "• AI_opt is level with DriveSafe, 91.7% against 89.2%, but the difference is not proven.\n• The chart on the left is an ROC curve, and every point on it is one possible cut off.\n   ◦ Along the bottom is the share of normal drivers wrongly flagged, the false positive rate. Up the side is the share of aggressive drivers caught, the true positive rate.\n   ◦ A very low cut off flags everyone, which is the top right. A very high one flags nobody, the bottom left. The ideal is the top left corner, where every aggressive driver is caught and no normal driver is flagged.\n   ◦ The dashed diagonal is what guessing would give.\n   ◦ The maroon AI_opt curve sits above the grey DriveSafe curve almost everywhere. The AUC is the area under each curve: 0.962 against 0.942.\n• DriveSafe is the app that recorded and scored the UAH trips. Both methods see exactly the same 60 second windows, and each driver is held out in the same way.\n• On balanced accuracy, AI_opt gets 91.7% and DriveSafe 89.2%. The cut off is the one that works best on the five training drivers, and it is then used unchanged on the sixth.\n• DriveSafe's score for the whole trip reaches 95.7%, because it remembers the complete trip rather than just a minute.\n• The line at the bottom right is the honest check.\n   ◦ Δ is AI_opt's balanced accuracy minus DriveSafe's, which is plus 2.5 points.\n   ◦ To see how sure that is, the 28 trips were redrawn at random 2,000 times and Δ worked out again each time. 95% of the results fall between minus 0.4 and plus 5.5.\n   ◦ That range includes zero, so AI_opt is level with DriveSafe rather than proven better.\n• Next, which inputs carry that accuracy, and whether four signals are really enough.")
    return s


def s10_ablation(prs, crest, logo):
    s = new(prs)
    head(s, P2, "Ablation and Sensitivity: Are Four Signals Enough?", 10, crest)
    label(s, MX, 1.55, 5.9, "Remove one input from AI_opt, refit: points lost", size=14)
    pic(s, "ablation.png", MX, 1.95, w=5.9, h=3.95)
    label(s, 6.85, 1.55, 5.88, "Add one signal to the four terms", size=14)
    pic(s, "signals_lollipop.png", 6.85, 1.95, w=5.88, h=3.95)
    rule(s, MX, 6.05, SW - MX, 6.05)
    pic(s, "eq_final6.png", MX, 6.28, w=6.62)
    tb(s, 7.6, 6.21, 5.14, 0.6, [[("ô: time over the limit,  ĵ: jerk", {"size": 14})],
                                 [("unseen UAH drivers: 81.5% → 87.9%", {"size": 14})]])
    notes(s, '• Four signals rank drivers well but are not enough to label them, and adding time over the limit and jerk to the index takes it from 81.5% to 87.9%.\n• The chart on the left removes one input from AI_opt at a time, fits it again, and shows how many points of balanced accuracy are lost.\n   ◦ Maroon bars are clear losses, dark grey is a small one and light grey is about zero. A negative value just means it did slightly better without that input.\n   ◦ "KAN terms" are the four index terms with the shapes from slide 7.\n   ◦ Keeping only the four terms loses 9.8 points, and keeping only DriveSafe\'s cues loses 8.2, so neither half works alone; it is the combination that works.\n   ◦ The parts that matter most on their own are the 5 minute memory, time over the limit, the acceleration term and very short headways. Speed, gap and lane barely matter alone, because the memory already contains them.\n• The chart on the right asks the opposite question: who said four signals are enough?\n   ◦ The four follow what NHTSA, the US National Highway Traffic Safety Administration, lists as aggressive driving: speeding, following too closely and unsafe lane changes, plus harsh acceleration. Nobody had checked whether four are enough.\n   ◦ The dashed line is the four terms alone, 80.1% on unseen UAH drivers. Each dot adds one more signal; maroon dots help and grey ones do not.\n   ◦ Time over the limit, the share of the minute spent more than 15% over the limit, helps most, reaching 85.2%.\n   ◦ Jerk comes second at 84.6%. Jerk is how fast the acceleration changes, like a sudden stab on the pedal. The 90th percentile is the value that 90% of the seconds stay below, so it picks up the sharpest moments without being thrown by one odd spike.\n   ◦ Headway under half a second, speed above the limit, lane changes and cornering, which is sideways acceleration in bends, help a little.\n   ◦ The grey ones add nothing: time to collision, following under one second, the 90th percentile of acceleration, sudden hard braking (large negative jerk), how much the speed goes up and down, harsh brakes and harsh accelerations.\n• So the two best signals were added to the index itself, and that is the formula at the bottom.\n   ◦ It works like the formula on slide 7: scaled terms with weights that add up to 1, giving a score from 0 to 100.\n   ◦ ô is the share of the minute spent more than 15% over the limit, and ĵ is the jerk divided by 1 m/s³ to put it on the same scale. On UAH it never goes above 0.58, so nothing gets cut off.\n   ◦ On unseen UAH drivers it goes from 81.5% to 87.9%, and the AUC from 0.90 to 0.95, with the weights fitted again without the tested driver each time. It is better for five of the six drivers.\n   ◦ The gain is 6.4 points, and its 95% range runs from 2.2 to 10.7. That does not include zero, so the gain is real.\n   ◦ In simulation, the same two signals raise the four terms from 86.8% to 89.9%.\n• The index needs a full minute of data, so the next question is whether an agent can decide sooner.')
    return s


def s11_agent(prs, crest, logo):
    s = new(prs)
    head(s, P3, "The RL Agent: Watch or Label", 11, crest)
    obox(s, MX, 1.65, 1.9, 0.9, "watch\n1 s or 5 s")
    obox(s, 2.95, 1.65, 2.15, 0.9, "state\nterms, memory, cues")
    obox(s, 5.45, 1.65, 1.75, 0.9, "label\naggressive / normal", color=MAROON)
    arrow(s, MX + 1.92, 2.1, 2.93, 2.1)
    arrow(s, 5.12, 2.1, 5.43, 2.1)
    label(s, MX, 2.9, 6.6, "Reward", size=16)
    rew = [("each second watched", "eq_wait.png"), ("correct / wrong label", "eq_label.png"),
           ("aggressive driver missed", "eq_miss.png"), ("danger of a second", "eq_danger.png")]
    for i, (t, img) in enumerate(rew):
        y = 3.35 + i * 0.7
        tb(s, MX, y, 2.75, 0.5, t, size=14, anchor=MSO_ANCHOR.MIDDLE)
        pic(s, img, 3.4, y + 0.06, h=0.38)
    label(s, 7.75, 1.6, 5.0, "Reward hacking, found and fixed", size=16)
    rows = [["", "before", "after"], ["labelled at second 1", "71%", "29%"], ["median watch", "1 s", "11 s"],
            ["UAH balanced accuracy", "87.4%", "84.5%"]]
    table(s, 7.75, 2.1, 4.98, 1.75, rows, [2.5, 1.24, 1.24], size=14,
          color_fn=lambda i, j: MAROON if j == 2 and i > 0 else None, bold_fn=lambda i, j: j == 2)
    tb(s, 7.75, 4.15, 4.98, 1.9, [[("Cause: ", {"bold": True, "size": 14}),
                                   ("the 5 min memory held the trip before the agent started watching.",
                                    {"size": 14})],
                                  [("Fix: ", {"bold": True, "size": 14}),
                                   ("memory of the watched seconds only.", {"size": 14})],
                                  [("Now: ", {"bold": True, "size": 14, "color": MAROON}),
                                   ("84.7 ± 0.8% over three seeds, after 17 s.", {"size": 14})]], space=8)
    notes(s, "• The agent watches a car second by second and decides for itself when it has seen enough to give a label.\n• The three boxes show one step.\n   ◦ It can watch one more second or skip ahead five.\n   ◦ The state is what it sees: the index terms, the memory and DriveSafe's cues, only for the seconds it has watched.\n   ◦ When it is ready it gives a label, aggressive or normal, and the episode ends.\n• The reward is the points it gains or loses, one row at a time.\n   ◦ Every second it waits costs a little. c_w is 0.002, which stops it from waiting forever. d_t is how dangerous that second was, from 0 to 1, and κ is 5, so in a very dangerous second waiting costs six times more.\n   ◦ A correct label earns plus 1 and a wrong one costs 1.\n   ◦ Missing an aggressive driver costs extra if that driver was dangerous. μ is 2 and max d is the worst danger seen, so a dangerous miss can cost up to 3 instead of 1.\n   ◦ The danger of a second comes from time to collision and headway. TTC starts to count below 4 seconds and the headway τ below h₀, which is one second, and the max takes whichever is worse. A TTC of 2 seconds gives a half squared, 0.25, and a headway of half a second also gives 0.25. With TTC above 4 seconds and headway above one second, the danger is zero.\n• On the right is the reward hacking that was found and fixed. Reward hacking is when an agent finds a shortcut to the reward without really doing the task.\n   ◦ Before the fix, it labelled 71% of the drivers at the very first second, with a median watch of one second and 87.4% accuracy. It was answering before it had looked.\n   ◦ The cause was the 5 minute memory. It held the minutes before the agent started watching, and since UAH labels the whole trip, that already gave the answer away.\n   ◦ The fix was to let the memory cover only the seconds the agent has watched.\n   ◦ After the fix, 29% are labelled at the first second, half of the drivers are watched for more than 11 seconds, and the accuracy is 84.5%. It is lower, but it is honest.\n   ◦ Over three training runs, the three seeds, it is 84.7% plus or minus 0.8, after 17 seconds on average.\n• That leaves two open questions about the reward.")
    return s


def s12_reward(prs, crest, logo):
    s = new(prs)
    head(s, P3, "Two Questions on the Reward", 12, crest)
    label(s, MX, 1.55, 6.0, "κ: how much danger raises the cost of waiting", size=14)
    pic(s, "kappa.png", MX, 1.95, w=5.9, h=3.6)
    tb(s, MX, 5.6, 5.9, 0.4, "Three seeds: 84.3% (κ = 2), 84.7% (κ = 5). κ hardly matters.", size=14)
    label(s, 6.9, 1.55, 5.8, "Harsh brake: 0.19 g is an ordinary stop", size=14)
    pic(s, "brakes_line.png", 6.9, 1.95, w=5.8, h=3.6)
    tb(s, 6.9, 5.6, 5.8, 0.4, "At 0.30 g only aggressive drivers, 1.9 per 100 km: a safety flag.", size=14)
    notes(s, "• Both questions come from the last meeting: κ turns out to hardly matter, and DriveSafe's harsh brake threshold is really an ordinary stop.\n• On the left is κ, how much danger raises the cost of waiting.\n   ◦ Along the bottom, κ goes from 0, where danger is ignored, up to 10.\n   ◦ The maroon line is balanced accuracy on UAH, with one training run for each value: 84.0, 84.2, 85.3, 84.5 and 83.4. The grey line is German highD, scored with the rule labels from slide 17. The light bars show how long the agent watches, about 17 seconds whatever κ is.\n   ◦ With one run, κ = 2 looks best. With three runs, three seeds, the difference disappears: 84.3% for κ = 2 and 84.7% for κ = 5. So κ = 5 was kept, and it barely matters.\n• On the right is the harsh brake threshold.\n   ◦ The threshold is in g, where 1 g is 9.81 m/s². DriveSafe's 0.19 g is about 1.9 m/s², a firm but ordinary stop at a red light.\n   ◦ Up the side is the number of harsh brakes per 100 km, in maroon for aggressive drivers and grey for normal ones.\n   ◦ At 0.11 g even normal drivers trigger about 3 per 100 km. From 0.19 g up, normal drivers trigger almost none.\n   ◦ At the proposed 0.30 g only aggressive drivers trigger it, but just 1.9 times per 100 km, about twice an hour on a motorway.\n   ◦ That is too rare to score a single minute of driving, so it works better as a safety flag, an alarm for one event, than as part of the score. It is also why harsh brakes added nothing on slide 10.\n• So far the car has rated its own driver. Next, it rates the cars around it.")
    return s


def s13_others(prs, crest, logo):
    s = new(prs)
    head(s, P3, "Rating the Six Cars Around the Ego", 13, crest)
    label(s, MX, 1.55, 6.4, "AUC per neighbour, one ego, SUMO highway", size=14)
    for k in range(4):
        rule(s, MX, 2.05 + k * 0.9, MX + 6.3, 2.05 + k * 0.9)
    grid = {(0, 0): "0.87", (0, 2): "0.80", (1, 0): "0.97", (1, 2): "0.73", (2, 0): "0.88", (2, 2): "0.89"}
    for (r, c), v in grid.items():
        tb(s, 1.1 + c * 1.85, 2.25 + r * 0.9, 1.25, 0.5, [[(v, {"bold": True, "size": 18})]], align=PP_ALIGN.CENTER,
           anchor=MSO_ANCHOR.MIDDLE)
    obox(s, 2.95, 3.15, 1.25, 0.5, "ego", size=16, color=MAROON)
    tb(s, MX, 4.9, 6.3, 0.35, [[("behind", {"bold": True, "size": 13}), ("            driving direction →            ",
                                                                           {"size": 13}),
                                ("ahead", {"bold": True, "size": 13})]], align=PP_ALIGN.CENTER)
    label(s, 7.3, 1.55, 5.4, "Own sensors only, truth never seen", size=14)
    pic(s, "eq_rebuild.png", 7.3, 1.98, w=5.4)
    pic(s, "others_heatmap.png", 7.3, 2.85, w=5.4, h=3.0)
    tb(s, MX, 5.5, 6.3, 0.8, "This closes the spring leak, where agent and truth read the same values.", size=14)
    notes(s, '• The car can also rate its six neighbours using only its own sensors, and when cars share what they see, the AUC reaches 0.92 to 0.96.\n• On the left, the ego, the car doing the rating, sits in the middle. Its six neighbours are ahead and behind in its own lane and in each side lane, within 60 metres, with behind on the left and ahead on the right.\n   ◦ Each number is the AUC for rating that neighbour.\n   ◦ The car directly behind scores best, 0.97, because its gap is simply the distance to the ego, which the ego measures exactly.\n   ◦ The car directly ahead scores lowest, 0.73, because its own gap to the car in front of it is often hidden from the ego.\n   ◦ The side lanes are between 0.80 and 0.89.\n• The ego never reads the other cars\' data. Like a radar, it measures each neighbour\'s range, which is the distance, its range rate, which is how fast that distance changes, and its sideways position, all with noise.\n• The formulas show how it rebuilds each neighbour\'s signals, and the hats mean "rebuilt from sensors".\n   ◦ The speed is the ego\'s own speed plus the range rate. If the ego does 100 km/h and the distance shrinks at 10 km/h, the neighbour is doing 90.\n   ◦ The acceleration is how fast that speed changes.\n   ◦ The gap is the range to the car in front of the neighbour, minus the range to the neighbour, minus one car length ℓ, and it only works when both cars are visible.\n   ◦ The same index formula then scores each neighbour.\n• The heatmap covers three simulated roads: highway, autobahn and urban.\n   ◦ The first column is one ego on its own, the second is three or more cars sharing what they see, and the third uses the exact true values, the best that is possible.\n   ◦ Sharing takes the highway from 0.87 to 0.92, against a best possible 0.94, and urban from 0.72 to 0.96, so it almost reaches the limit.\n   ◦ The truth here is the driver type planted in SUMO, which the ego never sees.\n• This also closes the leak from the spring, when the agent and the truth read the same simulator values and agreed 100% for the wrong reason. Now the ego only has its own noisy sensors.\n• Everything so far was fitted in one place. Does it work somewhere else?')
    return s


def s14_germany(prs, crest, logo):
    s = new(prs)
    head(s, P4, "From the US to Germany: Why It Broke, How It Was Fixed", 14, crest)
    pic(s, "us_germany_dumbbell.png", MX, 1.6, w=6.4, h=4.0)
    tb(s, MX, 5.75, 6.4, 0.7, "AUC on highD: trained on US jams only, v³ falls to 0.74; with simulated free flow, "
                              "0.91.", size=14)
    label(s, 7.4, 1.55, 5.3, "German ground truth, without labels", size=15)
    src = [("People", "2 to 3 raters on about 300 highD cars (planned)"),
           ("Effect on others", "cut in with TTC under 1.5 s"),
           ("Later behaviour", "rule breaks in the second half of the track"),
           ("Simulation", "SUMO autobahn with planted types")]
    for i, (t, d) in enumerate(src):
        y = 2.05 + i * 0.95
        tb(s, 7.4, y, 0.4, 0.4, [[(str(i + 1), {"font": HEAD, "size": 20, "color": MAROON})]])
        tb(s, 7.85, y, 4.85, 0.85, [[(t, {"bold": True, "size": 14.5})], [(d, {"size": 13.5})]], space=1)
    tb(s, 7.4, 5.9, 5.3, 0.5, "A car counts as aggressive only where independent sources agree.", size=14,
       color=MAROON, bold=True)
    notes(s, "• Moved from the US to Germany, the model broke for three reasons, and adding free flowing traffic and relative speed fixed it.\n• The chart shows how well each version ranks real German highD drivers, as an AUC.\n   ◦ The truth here is whether a car breaks a rule in the second half of its track, the test explained on slide 17.\n   ◦ Each row uses a different speed term: v, v squared or v cubed.\n   ◦ Grey is trained only on US jams from NGSIM. Maroon adds simulated free flowing traffic, fast open roads from SUMO. The white diamond is fitted directly in Germany, the best that is possible.\n   ◦ v cubed goes from 0.74 to 0.91, v squared from 0.84 to 0.92, and v stays at 0.93.\n• It broke for three reasons.\n   ◦ US data is mostly jams, so the model never saw fast, open traffic.\n   ◦ The gap was in metres, so dense traffic looked like tailgating.\n   ◦ A steep speed curve made fast but normal autobahn driving look aggressive.\n• Adding free flowing traffic to the training, and measuring speed against the limit and the traffic around, fixed most of it.\n• On the right is the ground truth for Germany, the true answer the model is checked against. Germany has no labels: nobody told these drivers how to drive, so there is no answer sheet, and the truth has to come from sources that do not use the model's own inputs.\n   ◦ People: two or three raters judging about 300 highD cars, with their agreement measured. This one is planned, not done.\n   ◦ The effect on others: a cut in that leaves the car behind with less than 1.5 seconds to collision.\n   ◦ Later behaviour: rule breaks in the second half of the track.\n   ◦ And simulation: a SUMO autobahn with planted driver types.\n• A car only counts as aggressive where these independent sources agree.\n• Every transfer followed the same loop: apply the model unchanged, find the cause of each failure on single cars, change exactly one thing, and test again on data not seen before.\n• The same loop was then carried to India.")
    return s


def s15_three(prs, crest, logo):
    s = new(prs)
    head(s, P4, "From the US to Germany and India: 9 of 10 Roads Above 90%", 15, crest)
    pic(s, "three_dumbbell.png", MX, 1.6, w=8.1, h=4.85)
    label(s, 9.1, 1.65, 3.6, "Four steps", size=16)
    steps = [("L0", "US model unchanged: India 72 to 78%"), ("L1", "inputs relative to local traffic"),
             ("L2", "cut off from local drivers"), ("L3", "refit, countries weighted equally")]
    for i, (b, t) in enumerate(steps):
        y = 2.15 + i * 0.85
        tb(s, 9.1, y, 0.6, 0.4, [[(b, {"bold": True, "size": 16, "color": MAROON})]])
        tb(s, 9.75, y, 2.95, 0.8, t, size=14)
    pic(s, "eq_l1.png", 9.1, 5.55, h=0.62)
    tb(s, 9.1, 6.3, 3.6, 0.5, "seeds simulated after the last change, scored once", size=12.5)
    notes(s, '• A model fitted only on simulated US roads gets above 90% on 9 of 10 roads in three countries, after four steps.\n• Each row is one road, scored on unseen simulation seeds, meaning new simulated traffic that was never used for fitting.\n   ◦ Grey is the US model unchanged, maroon is after local adaptation, and the shaded band is above 90%.\n   ◦ The seven US roads in SUMO end up between 91 and 99.6%. Light highway traffic rises from 83 to 91.2. Medium highway traffic dips slightly, from about 98 to 95.5, but stays above 90.\n   ◦ The German autobahn is at 94.9%, almost unchanged.\n   ◦ The Indian arterial, a main city road, rises from 72 to 93.9%.\n   ◦ The Indian junction, a crossing with traffic lights, rises from 78 to 88%, the only road below 90.\n   ◦ The Indian roads mix cars, motorcycles and rickshaws that do not keep to lanes, and they are calibrated on real drone video from Delhi and Noida.\n• The four steps are on the right.\n   ◦ L0 is the US model unchanged. India only gets 72 to 78%, because its traffic is slower, denser and mixed.\n   ◦ L1 measures every input relative to the local traffic.\n   ◦ L2 picks the cut off from local drivers, and that is the big step.\n   ◦ L3 fits the weights again with every country counting equally, so the many US drivers do not dominate.\n• The formula below is L1, and it compares each car with the typical car on its own road.\n   ◦ x is any input, for example speed. The median is the middle value across all the cars on that road.\n   ◦ IQR, the interquartile range, is how spread out the middle half of the cars is: sort them, then take the value three quarters of the way up minus the value one quarter of the way up.\n   ◦ For example, on a Delhi road with a median of 30 km/h and an IQR of 10, a car doing 50 gets 2. On an autobahn with a median of 120 and an IQR of 20, a car doing 160 also gets 2. Both are fast for where they are.\n• The line at the bottom is about honesty. Every choice was made on two validation seeds, 5 and 6. Then five brand new seeds, 15 to 19, were simulated and scored once, so nothing was tuned on the test.\n• The junction reached 91 and 90 on two earlier test sets, and this test has only 133 aggressive drivers, so two points is within the noise.\n• Now the proof on single drivers, picked at random.')
    return s


def clip_grid(s, kind):
    cw, gap = 3.95, (SW - 2 * MX - 3 * 3.95) / 2
    ch = cw * 9 / 16
    for k in range(6):
        x, y = MX + (k % 3) * (cw + gap), 1.5 + (k // 3) * (ch + 0.14)
        movie(s, f"{kind}_{k + 1:02d}", x, y, w=cw, h=ch)
    return 1.5 + 2 * ch + 0.14


def s16_clips_sim(prs, crest, logo):
    s = new(prs)
    head(s, P5, "Random Drivers in Three Countries, Simulated: 5 of 6 Correct", 16, crest)
    y = clip_grid(s, "sim")
    tb(s, MX, y + 0.28, SW - 2 * MX, 0.6, "Drawn at random from the final test seed, never used for fitting; the "
                                         "model never sees the type. The one miss: 0.44 against a cut off of 0.42.",
       size=14)
    notes(s, "• Six drivers were drawn at random, with nothing picked by hand, and five of the six were judged correctly.\n• Dr. Daher asked to check single drivers chosen at random, including cases where the model and the label disagree.\n• They were drawn by a random number generator with a fixed seed, from the final test seed, traffic that was never used for fitting or choosing. Three are aggressive and three are not, across US, German and Indian roads.\n• In each clip:\n   ◦ The top left shows the country and the road, and the true type planted in SUMO. That is only there for the audience; the model never sees it.\n   ◦ The top right shows how many seconds the model has watched, and the playback speed; 5× means five times faster than real time.\n   ◦ The maroon car with the glow is the one that was drawn, and along the bottom is its index, live, with the coloured bar of the four terms.\n   ◦ The model watches the first minute and then decides, and the verdict appears at the end of each clip.\n• The top row is a US highway (aggressive), a US merge (aggressive) and a US roundabout (normal). The bottom row is a German autobahn (normal), an Indian arterial (normal) and an Indian junction (aggressive).\n• The one wrong call is the normal motorcycle on the Indian arterial. It weaves and sits close behind cars, so its lane and gap terms rise.\n   ◦ The model's output, the probability of aggressive, was 0.44 against a cut off of 0.42, so it was flagged by a hair. A borderline case.\n• Next, the same check on real cars in the same three countries.")
    return s


def s17_clips_real(prs, crest, logo):
    s = new(prs)
    head(s, P5, "Random Cars on Real Roads: US, Germany, India", 17, crest)
    y = clip_grid(s, "real")
    pic(s, "eq_rule.png", MX, y + 0.18, h=0.55)
    tb(s, 7.0, y + 0.25, SW - MX - 7.0, 0.6, "3 of 6 correct; over all cars 71 to 80% (AUC 0.83 US-101, 0.90 highD, "
                                            "0.81 Delhi).", size=13.5)
    tb(s, MX, SH - 0.42, 9, 0.25, "Data: NGSIM US-101; highD (Krajewski et al., 2018); IIT Delhi drone data "
                                  "(Ali et al., 2025)", size=10)
    notes(s, '• On real roads with no labels, the model judged the careful cars correctly but missed the rule breakers, two of them by a hair.\n• The roads are US-101 in Los Angeles from NGSIM, a German motorway from highD drawn on the real aerial photo, and Delhi from drone video recorded by IIT Delhi.\n• These are real cars, so there is no label, and each one is judged by what it does later. The model only watches the first half of each car\'s track.\n• The formula at the bottom left defines the truth.\n   ◦ H₂ is the seconds in the second half of the track.\n   ◦ A second counts as a rule break if the headway, gap divided by speed, is under 0.9 seconds, or if the car is 20% or more over the limit. The ∨ means "or", and the bold 1 equals 1 when the condition is true and 0 when it is not.\n   ◦ The fraction is the share of second half seconds with a rule break, and if that share is at least half, the car counts as aggressive.\n   ◦ For example, a second half of 40 seconds with 25 rule break seconds gives 0.625, so the car counts as aggressive.\n• The model flags the top 20% of cars on each road by index. 20% is the share of aggressive drivers in the simulation, fixed before looking at any real result.\n• Three of the six were right.\n   ◦ On every road, the car that kept to the rules was judged correctly, and the car that broke them was missed.\n   ◦ Two of the misses were just under the cut off: 25.2 against 27.1 on US-101, and 23.3 against 23.4 in Delhi.\n   ◦ The German car followed closely the whole time but scored 32 against a cut off of 35.6. Close following is common on German motorways, so the top 20% starts high.\n• Over all the cars it gets 71 to 80%: 71% on US-101, 80% on highD and 71% in Delhi, with AUCs of 0.83, 0.90 and 0.81.\n• That is the honest limit of judging a car from half a track with no labels.\n• Next, why each flag can be explained.')
    return s


def s18_explain(prs, crest, logo):
    s = new(prs)
    head(s, P5, "Explainable Over Time", 18, crest)
    w, h = movie(s, "explain_dashcam", MX, 1.5, h=5.1)
    x = MX + w + 0.4
    pic(s, "explain.png", x, 1.55, w=SW - MX - x, h=3.6)
    tb(s, x, 5.3, SW - MX - x, 1.2, [[("Left: ", {"bold": True, "size": 14, "color": MAROON}),
                                      ("the index, term by term, while the driver drives.", {"size": 14})],
                                     [("Right: ", {"bold": True, "size": 14, "color": MAROON}),
                                      ("the whole trip: 36.7 against 25.8; 64% from the gap.", {"size": 14})]], space=6)
    tb(s, MX, SH - 0.42, 8, 0.25, "Footage: UAH-DriveSet (Romera et al., 2016)", size=10)
    notes(s, "• Every score can be taken apart into its four terms, both second by second and over a whole trip.\n• On the left is driver D2's aggressive trip on the motorway, real dashcam footage at four times speed.\n   ◦ The box shows the speed, the gap and the index with its coloured bar, the same as on slide 2.\n   ◦ The black panel below draws the four terms as the video plays, each averaged over 5 seconds.\n   ◦ At this moment the index of 50 is 26 from speed, 1 from acceleration, 23 from the gap and 1 from lane offset, so half of it is speed and almost half is the gap.\n• On the right is the same driver over the whole trip.\n   ◦ Along the bottom is minutes into the trip, and up the side the index averaged over 60 seconds.\n   ◦ The coloured areas are the aggressive trip, stacked term by term: maroon for speed, pink for acceleration, dark grey for the gap and light grey for lane offset.\n   ◦ The dashed line is the same driver's normal trip, as a total only.\n• The aggressive trip averages 36.7 against 25.8 for the normal one. Of that 10.9 point difference, 64% comes from the gap, following closely, and 29% from speed.\n• That is what explainable means here: any flag can be traced back to the term that caused it.\n• Finally, the index and the agent side by side.")
    return s


def s19_side(prs, crest, logo):
    s = new(prs)
    head(s, P5, "Index and Agent: Strengths Side by Side", 19, crest)
    rows = [["", "AI_opt (index)", "PPO agent"],
            ["UAH balanced accuracy", "91.7%", "84.7 ± 0.8% (three seeds)"],
            ["time to a decision", "60 s window and 5 min memory", "12 to 17 s, chosen by the agent"],
            ["explainability", "9 named inputs with weights", "physical reward; policy is a network"],
            ["transfer to Germany", "AUC 0.82 on highD (formula 0.90)", "84% on highD, 59 to 64% in cities"],
            ["best use", "scoring, reports, insurance", "in the loop: decide fast, react to danger"]]
    table(s, MX, 1.7, SW - 2 * MX, 4.0, rows, [3.2, 4.45, 4.48], size=15)
    tb(s, MX, 6.0, SW - 2 * MX, 0.5, "The agent decides when to look; the index explains what it saw.", size=16,
       bold=True, color=MAROON)
    notes(s, "• The index is more accurate and easier to read; the agent is faster and decides for itself when to look.\n• Going row by row:\n   ◦ On UAH, AI_opt gets 91.7% and the agent 84.7%, plus or minus 0.8 over three training runs.\n   ◦ AI_opt needs a 60 second window and a 5 minute memory. The agent decides in 12 to 17 seconds, and it chooses when.\n   ◦ AI_opt has 9 named inputs with weights (the four terms, the memory and the four cues), so every weight can be read. The agent's reward is built from physics, but its policy, the rule that chooses between waiting and labelling, is a neural network that cannot be read.\n   ◦ In Germany, AI_opt gets an AUC of 0.82 on highD while the plain formula gets 0.90, because DriveSafe's cues were tuned to the UAH trips. The agent gets 84% on highD and 59 to 64% on German city drone recordings.\n   ◦ AI_opt suits scoring, reports and insurance. The agent suits the car's own control loop, where it has to decide fast and react to danger.\n• The two work together: the agent decides when to look, and the index explains what it saw.\n• Last, the conclusion and the limits.")
    return s


def s20_conclusion(prs, crest, logo):
    s = new(prs)
    head(s, P5, "Conclusion and Limits", 20, crest)
    nums = [("91.7%", "on unseen real drivers, level with DriveSafe (89.2%)"),
            ("9 / 10", "simulated roads above 90%, US to Germany to India"),
            ("5 / 6", "random simulated drivers labelled correctly")]
    cw = (SW - 2 * MX) / 3
    for i, (n, t) in enumerate(nums):
        tb(s, MX + i * cw, 1.65, cw - 0.3, 0.9, [[(n, {"font": HEAD, "size": 44, "color": MAROON})]])
        tb(s, MX + i * cw, 2.6, cw - 0.4, 0.8, t, size=15)
    rule(s, MX, 3.65, SW - MX, 3.65, color=MAROON, width=1.0)
    label(s, MX, 3.85, 5.9, "Limits", size=16)
    lines(s, MX, 4.3, 5.9, ["lead over DriveSafe not significant (six drivers)",
                            "India: simulated on real drone data; junction 88%",
                            "real roads, no labels: 71 to 80% from half a track"], size=15, step=0.6)
    label(s, 6.85, 3.85, 5.88, "Added to the index", size=16)
    lines(s, 6.85, 4.3, 5.88, ["time over the limit and jerk, now index terms",
                               "unseen UAH drivers: 81.5% → 87.9% (AUC 0.90 → 0.95)",
                               "AI_opt already has time over the limit; jerk adds 0.4"], size=15, step=0.6)
    notes(s, "• To finish: three results, three honest limits, and the two behaviours the index was missing are now part of it.\n• The three numbers at the top:\n   ◦ 91.7% on unseen real drivers, level with DriveSafe's 89.2%.\n   ◦ 9 of 10 simulated roads above 90%, from the US to Germany and India.\n   ◦ 5 of 6 random simulated drivers labelled correctly.\n• The limits on the left:\n   ◦ The lead over DriveSafe is not significant. There are only six labelled drivers, and the range of the difference includes zero, as slide 9 showed.\n   ◦ India is simulated traffic calibrated on real drone data, not labelled Indian drivers, and the junction stays at 88%.\n   ◦ On real roads with no labels, judging from half a track gets 71 to 80%, as slide 17 showed.\n• What was added to the index, on the right:\n   ◦ Time over the limit and jerk are now terms of the index, as on slide 10.\n   ◦ On unseen UAH drivers it goes from 81.5% to 87.9%, and the AUC from 0.90 to 0.95.\n   ◦ AI_opt already includes time over the limit as one of DriveSafe's cues, and adding jerk to it gives only 0.4 points, within the noise, so AI_opt stays as it is.\n• Behind these numbers sit three assumptions: UAH labels are the instructions given for the whole trip, aggression in simulation is planted through the driver settings, and where there are no labels, the truth is a later rule break.\n• Thank you. Questions are welcome.")
    return s


SLIDES = [s01_title, s02_motivation, s03_contents, s04_terms, s05_semester, s06_agents, s07_shapes, s08_aiopt,
          s09_sota, s10_ablation, s11_agent, s12_reward, s13_others, s14_germany, s15_three, s16_clips_sim,
          s17_clips_real, s18_explain, s19_side, s20_conclusion]


def main(out):
    prs = Presentation(SRC)
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    tmp = tempfile.mkdtemp()
    crest, logo = os.path.join(tmp, "crest.png"), os.path.join(tmp, "logo.png")
    with zipfile.ZipFile(SRC) as z:
        open(crest, "wb").write(z.read("ppt/media/image-2-1.png"))
        open(logo, "wb").write(z.read("ppt/media/image-1-1.png"))
    ids = prs.slides._sldIdLst
    for sid in list(ids):
        prs.part.drop_rel(sid.rId)
        ids.remove(sid)
    for fn in SLIDES:
        transition(fn(prs, crest, logo))
    prs.save(out)
    print("written", out, len(SLIDES), "slides")


if __name__ == "__main__":
    main(sys.argv[1])
