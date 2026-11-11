"""
Polish Hadi's edited 9 Nov deck (an exported .pptx copy of ../9-11-2026/updated - sill unpolished.key) without changing its
content: deck fonts and colours on tables and text, slide 5 bottom laid out inside the slide with the LaTeX written
as plain symbols, slide 6 text as one column, kicker and title on the two slides without one, page numbers, and
Hadi's two notes carried out (slide 4 cell: KAN formula; slide 8 note: slides 8, 9, 10 removed).

    python scripts/polish_nov9_deck.py IN.pptx OUT.pptx
"""
import copy
import re
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

MAROON, INK, MUTED, TINT, WHITE = "7A1F2B", "222222", "6B6B6B", "F6F0F1", "FFFFFF"
BODY, HEAD = "Arial", "Georgia"
rgb = RGBColor.from_string


def font(run, size=None, bold=None, color=INK, name=BODY):
    run.font.name = name
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = rgb(color)


def style_table(tbl, size, first_col_bold=True):
    for r, row in enumerate(tbl.rows):
        for c, cell in enumerate(row.cells):
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(MAROON if r == 0 else (TINT if r % 2 == 0 else WHITE))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    keep_bold = run.font.bold
                    font(run, size, True if r == 0 or (c == 0 and first_col_bold) else keep_bold,
                         WHITE if r == 0 else INK)


def move(sh, x, y, w=None, h=None):
    sh.left, sh.top = Inches(x), Inches(y)
    if w is not None:
        sh.width = Inches(w)
    if h is not None:
        sh.height = Inches(h)


def paragraphs(shapes):
    """[(runs [(text, bold)], is_bullet)] from text shapes, empty paragraphs dropped"""
    out = []
    for sh in shapes:
        for p in sh.text_frame.paragraphs:
            runs = [(r.text, bool(r.font.bold)) for r in p.runs if r.text]
            if not runs:
                continue
            pPr = p._p.find(qn("a:pPr"))
            bullet = pPr is not None and pPr.find(qn("a:buChar")) is not None
            out.append((runs, bullet))
    return out


def text_box(slide, x, y, w, h, paras, size, gap=4, color=INK, first_bold=False):
    tbox = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tbox.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, (runs, bullet) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        for item in runs:
            text, bold = item[0], item[1]
            for piece, is_sub in subscripts(text):
                r = p.add_run()
                r.text = piece
                font(r, size, bold or (first_bold and i == 0), color)
                if is_sub:
                    r.font._rPr.set("baseline", "-25000")
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.2)))
            pPr.set("indent", str(-Inches(0.16)))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
    return tbox


def subscripts(text):
    """'B_j(x)' or 'c_{ij}' -> [('B', False), ('j', True), ('(x)', False)]"""
    out, pos = [], 0
    for m in re.finditer(r"_\{([^}]*)\}|_(\w)", text):
        if m.start() > pos:
            out.append((text[pos:m.start()], False))
        out.append((m.group(1) or m.group(2), True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out or [("", False)]


def remove(sh):
    sh._element.getparent().remove(sh._element)


def kicker_title(slide, src_slide, kicker, title):
    """copy the kicker, title and crest of a styled slide, with new text"""
    for sh in src_slide.shapes:
        if sh.name in ("TextBox 1", "TextBox 2", "Picture 3"):
            el = copy.deepcopy(sh._element)
            slide.shapes._spTree.insert(2, el)
            if sh.name == "Picture 3":
                rid = sh._element.xpath(".//a:blip/@r:embed")[0]
                part = src_slide.part.related_part(rid)
                new_rid = slide.part.relate_to(part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
                el.xpath(".//a:blip")[0].set(qn("r:embed"), new_rid)
    for sh in slide.shapes:
        if sh.name == "TextBox 1" and sh.text_frame.text.isupper():
            sh.text_frame.paragraphs[0].runs[0].text = kicker
        elif sh.name == "TextBox 2":
            sh.text_frame.paragraphs[0].runs[0].text = title


def page_number(slide, src_slide, n, total):
    have = [sh for sh in slide.shapes if sh.name == "TextBox 4" and "/" in sh.text_frame.text]
    if not have:
        src = [sh for sh in src_slide.shapes if sh.name == "TextBox 4"][0]
        slide.shapes._spTree.append(copy.deepcopy(src._element))
        have = [sh for sh in slide.shapes if sh.name == "TextBox 4" and "/" in sh.text_frame.text]
    have[0].text_frame.paragraphs[0].runs[0].text = f"{n} / {total}"


BLUE, LINE = "4A6FA5", "E3DADC"


def rect(slide, x, y, w, h, fill, line=None):
    from pptx.enum.shapes import MSO_SHAPE
    r = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.adjustments[0] = 0.06
    r.fill.solid()
    r.fill.fore_color.rgb = rgb(fill)
    if line:
        r.line.color.rgb = rgb(line)
    else:
        r.line.fill.background()
    r.shadow.inherit = False
    return r


def label(slide, x, y, text, size, color, w=5.0):
    return text_box(slide, x, y, w, 0.35, [([(text, True)], False)], size, color=color)


def card(slide, x, y, w, h, head, body, fill):
    rect(slide, x, y, w, h, fill)
    dark = fill == MAROON
    label(slide, x + 0.2, y + 0.12, head, 14, WHITE if dark else MAROON)
    text_box(slide, x + 0.2, y + 0.47, w - 0.4, h - 0.5, [([(body, False)], False)], 12, color=WHITE if dark else INK)


def circle(slide, x, y, n):
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.38), Inches(0.38))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(MAROON)
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = n
    font(r, 13, True, WHITE)


def equation(tex, name):
    import os
    import tempfile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=30, color="#" + INK)
    path = os.path.join(tempfile.mkdtemp(), name + ".png")
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def pic(slide, path, x, y, h=None, scale=0.5):
    from PIL import Image
    hpx = Image.open(path).size[1]
    return slide.shapes.add_picture(path, Inches(x), Inches(y), height=Inches(hpx / 300 * scale))


def main(src, out):
    prs = Presentation(src)
    S = list(prs.slides)
    ref = S[1]                                  # a slide with the deck's kicker, title, crest and page number

    # slide 2: trip memory table, label and braking example in deck style
    s = S[1]
    for sh in s.shapes:
        if sh.has_table:
            move(sh, 0.6, 4.35, 7.9)
            style_table(sh.table, 12)
        elif sh.name.startswith("TRIP MEMORY"):
            move(sh, 0.6, 3.92, 6.0, 0.3)
            for r in sh.text_frame.paragraphs[0].runs:
                font(r, 13, True, MAROON)
        elif sh.name.startswith("Exemplified"):
            paras = paragraphs([sh])
            remove(sh)
            text_box(s, 8.85, 4.35, 3.9, 2.4, paras, 13, gap=5, first_bold=True)

    # slide 3: kicker, title, table inside the slide
    s = S[2]
    kicker_title(s, ref, "DRIVESAFE", "DriveSafe's formulas, output by output")
    for sh in s.shapes:
        if sh.has_table:
            move(sh, 0.6, 1.45, 12.13, 5.45)
            style_table(sh.table, 11)
            for row in sh.table.rows:
                row.height = Inches(5.45 / len(sh.table.rows))

    # slide 4: Hadi's note in the table -> the formula with the KAN shapes (weights from data/kan_shapes_weights.json)
    s = S[3]
    for sh in s.shapes:
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    if "I want to replace" in cell.text_frame.text:
                        p = cell.text_frame.paragraphs[0]
                        for r in p.runs[1:]:
                            r._r.getparent().remove(r._r)
                        p.runs[0].text = "AI = 100 · (0.40 v³ + 0.10 a + 0.40 g + 0.10 ℓ)   (KAN shapes: speed cubed, acceleration straight)"
                        for extra in cell.text_frame.paragraphs[1:]:
                            extra._p.getparent().remove(extra._p)
            style_table(sh.table, 14)

    # slide 5: chart and cards slightly smaller, bottom three blocks inside the slide, LaTeX as plain symbols
    s = S[4]
    for sh in list(s.shapes):
        if sh.name == "Picture 5":
            move(sh, 0.6, 1.4, 7.8, 7.8 * 3.3 / 8.6)
        elif sh.name in ("Rounded Rectangle 6", "Rounded Rectangle 9"):
            move(sh, 8.9, 1.5 if sh.name.endswith("6") else 3.05, 3.85, 1.35)
        elif sh.name in ("TextBox 7", "TextBox 10"):
            move(sh, 9.1, 1.62 if sh.name.endswith("7") else 3.17, 3.5)
        elif sh.name in ("TextBox 8", "TextBox 11"):
            move(sh, 9.1, 2.2 if sh.name.endswith("8") else 3.75, 3.5)
    blocks = {sh.name[:9]: sh for sh in s.shapes if sh.has_text_frame}
    a, b, c = blocks["Reference"], blocks["the same "], blocks["$x_k(t)$:"]
    img = [sh for sh in s.shapes if sh.name == "pasted-movie.png"][0]
    pa, pb = paragraphs([a]), paragraphs([b])
    latex = {"$x_k(t)$": "xₖ(t)", "$k$": "k", "$t$": "t", "$\\text{now} - t$": "now − t",
             "$e^{-(\\text{now}-t)/\\tau}$": "e^(−(now − t)/τ)", "$\\tau$": "τ", "$\\bar{x}_k$": "x̄ₖ"}
    pc = []
    for runs, bullet in paragraphs([c]):
        t = "".join(x for x, _ in runs)
        for k, v in sorted(latex.items(), key=lambda kv: -len(kv[0])):
            t = t.replace(k, v)
        head, _, rest = t.partition(":")
        pc.append(([(head + ":", True), (rest, False)], True))
    # the "Reference = ..." paragraph holds the label and the equation in one line: break after the colon
    first = pa[0][0]
    pa[0] = (first[:2], False)
    pa.insert(1, (first[2:], False))
    for sh in (a, b, c):
        remove(sh)
    text_box(s, 0.6, 4.6, 4.05, 2.5, pa, 11, gap=3)
    text_box(s, 4.85, 4.6, 3.85, 2.5, pb, 11, gap=2, first_bold=True)
    move(img, 8.9, 4.55, 3.0, 3.0 * img.height / img.width)
    text_box(s, 8.9, 4.6 + 3.0 * img.height / img.width + 0.05, 3.85, 1.6, pc, 9.5, gap=1)

    # slide 6: the right hand text as short cards (same content, less text)
    s = S[5]
    for sh in [sh for sh in s.shapes if sh.has_text_frame and sh.name not in ("TextBox 1", "TextBox 2", "TextBox 4")]:
        remove(sh)
    x0, w0 = 7.95, 4.8
    card(s, x0, 1.5, w0, 1.0, "Our formula", "shape chosen by hand: speed straight, acceleration squared", TINT)
    card(s, x0, 2.65, w0, 1.25, "The KAN",
         "shape learned from the data: one curve per signal, how much each value pushes toward aggressive; "
         "the curves are added into the score", MAROON)
    rect(s, x0, 4.05, w0, 3.0, WHITE, line=LINE)
    label(s, x0 + 0.2, 4.15, "Reading a chart  (e.g. speed, top left)", 13, MAROON)
    rows = [("x-axis", "the signal's value, scaled 0 to 1:  120 km/h ÷ 150 = 0.8,  0.5 m/s² ÷ 5 = 0.1  (others the same way)"),
            ("y-axis", "points toward aggressive that value adds")]
    y = 4.55
    for k, v in rows:
        text_box(s, x0 + 0.2, y, 1.0, 0.5, [([(k, True)], False)], 12)
        text_box(s, x0 + 1.15, y, w0 - 1.35, 0.6, [([(v, False)], False)], 12)
        y += 0.68
    for color, name in ((BLUE, "real drivers (UAH)"), (MAROON, "SUMO drivers")):
        ln = s.shapes.add_connector(1, Inches(x0 + 0.2), Inches(y + 0.12), Inches(x0 + 0.85), Inches(y + 0.12))
        ln.line.color.rgb = rgb(color)
        ln.line.width = Pt(3)
        text_box(s, x0 + 1.15, y, w0 - 1.35, 0.3, [([(name, False)], False)], 12)
        y += 0.42

    # slide 7: the two pasted images rebuilt as four cards with typeset equations
    s = S[6]
    kicker_title(s, S[5], "KAN, RE-EXPLAINED", "The KAN as equations")
    for sh in [sh for sh in s.shapes if sh.name == "pasted-movie.png"]:
        remove(sh)
    E = {k: equation(v, k) for k, v in {
        "model": r"$P(\mathrm{aggressive}) = \sigma\left(b + \sum_i \phi_i(x_i)\right),\quad \sigma(z) = \frac{1}{1+e^{-z}}$",
        "ours": r"$\mathrm{AI} = 0.25\,v + 0.35\,a^2 + 0.30\,g + 0.10\,\ell$",
        "phi": r"$\phi_i(x) = w_i\,\mathrm{silu}(x) + \sum_j c_{ij}\,B_j(x)$",
        "loss": r"$L = -\sum \left[\,y \log P + (1-y)\log(1-P)\,\right]$",
        "fit": r"$\phi_{speed} \approx 4.9\,v^3,\;\; \phi_{accel} \approx 9.7\,a,\;\; \phi_{gap} \approx 3.6\,g^2,\;\; \phi_{lane} \approx 2.1\,\ell$"}.items()}
    cards = [
        ("1", "The model", ["model"], ["x_i: one input per signal, scaled to about 0 to 1 (speed / 150, |a| / 5, gap, lane, ...)",
                                       "φ_i: a learned function for that input, the curve on the slide",
                                       "the functions are added, the sigmoid turns the sum into a probability"]),
        ("2", "Compared with our formula", ["ours"], ["our formula: each φ_i fixed by hand",
                                                     "the KAN: each φ_i is free, so it can take any shape"]),
        ("3", "How each φᵢ is built", ["phi"], ["B_j(x): fixed smooth bumps (cubic B-splines, a grid of 5) along the x-axis",
                                               "c_{ij}: the height of each bump, the trained parameters",
                                               "the sum of the bumps can form any smooth curve: straight, bent, U-shaped"]),
        ("4", "Training, then reading the result", ["loss", "fit"],
         ["labelled UAH windows (y = 1 aggressive, 0 normal): c_{ij}, w_i and b adjusted by gradient descent, so each "
          "curve takes the shape that best separates aggressive from normal",
          "each φ_i then fitted with a·f(x) + c, f ∈ {x, x², x³, √x, |x|, eˣ}: best R² wins (simpler kept if within "
          "0.01); for real drivers:"])]
    W, H = 5.95, 2.65
    for i, (n, head, eqs, lines) in enumerate(cards):
        x, y = 0.6 + (i % 2) * (W + 0.23), 1.5 + (i // 2) * (H + 0.2)
        rect(s, x, y, W, H, TINT)
        circle(s, x + 0.2, y + 0.18, n)
        label(s, x + 0.72, y + 0.2, head, 14, MAROON)
        yy = y + 0.68
        for k in eqs if k != "fit" else []:
            pass
        if eqs == ["loss", "fit"]:
            pic(s, E["loss"], x + 0.3, yy, 0.36)
            text_box(s, x + 0.3, yy + 0.48, W - 0.55, 1.0, [([(t, False)], True) for t in lines], 10.5, gap=2)
            pic(s, E["fit"], x + 0.3, y + H - 0.48, 0.3)
        else:
            hh = 0.5 if eqs == ["model"] else 0.36
            pic(s, E[eqs[0]], x + 0.3, yy, hh)
            text_box(s, x + 0.3, yy + hh + 0.15, W - 0.55, 1.3, [([(t, False)], True) for t in lines], 11.5, gap=3)

    # Hadi's note on slide 8: remove slides 8, 9, 10
    ids = prs.slides._sldIdLst
    for sid in list(ids)[7:]:
        prs.part.drop_rel(sid.rId)
        ids.remove(sid)
    S = list(prs.slides)
    for n, sl in enumerate(S[1:], 2):
        page_number(sl, ref, n, len(S))
    prs.save(out)
    print("written", out, len(S), "slides")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
