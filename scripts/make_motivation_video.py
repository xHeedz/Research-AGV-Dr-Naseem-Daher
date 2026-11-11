"""
Opening video for the presentation: "normal or aggressive? you decide". Three real UAH windows; for each, 10 s of the road
video with the speed and the gap to the car ahead, a countdown, then what the dataset says and what the index says.

    python scripts/make_motivation_video.py [--out ../26-10-2026/motivation_video.mp4]

Needs the two Swift helpers in scripts/video/ (AVFoundation, no ffmpeg): compiled on first run into a temporary folder.
Video time = data time + (data start - video start), as in scripts/label_audit_uah.py.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from datasets.windows import TERM_COLS, per_second_terms  # noqa: E402
from model.aggressiveness_model import REF_CUTOFFS, reference_score  # noqa: E402
from label_audit_uah import trip_info  # noqa: E402

W, H, FPS = 1280, 720, 15
DEEP, MAROON, GOLD, WHITE, PINK = (78, 15, 26), (122, 31, 43), (201, 154, 46), (255, 255, 255), (232, 201, 206)
COL = {"normal": (217, 164, 65), "aggressive": (214, 72, 86)}
FONTS = "/System/Library/Fonts/Supplemental/"


def font(name, size):
    return ImageFont.truetype(FONTS + {"head": "Georgia.ttf", "body": "Arial.ttf", "bold": "Arial Bold.ttf"}[name], size)


ROUNDS = [
    {"trip": "20151111123124-25km-D1-NORMAL-MOTORWAY", "t0": 41.9,
     "verdict": ["About 105 km/h, around 23 m behind the car ahead.",
                 "On video: steady motorway driving behind trucks, in a 120 km/h zone.",
                 "Who is right?"]},
    {"trip": "20151111125233-24km-D1-AGGRESSIVE-MOTORWAY", "t0": 393.9,
     "verdict": ["Watch the end: the gap shrinks from 52 m to 13 m in 6 seconds.",
                 "The dataset was right. The index reacted too late."]},
    {"trip": "20151120133502-26km-D2-AGGRESSIVE-MOTORWAY", "t0": 864.6,
     "verdict": ["85 km/h only 9 m behind the car ahead, then hard braking.",
                 "Here everyone agrees."]},
]


def ease(x):
    x = float(np.clip(x, 0, 1))
    return 1 - (1 - x) ** 3


def text(d, xy, s, f, fill, anchor="la", alpha=1.0, base=None):
    if alpha <= 0:
        return
    if alpha >= 1 or base is None:
        d.text(xy, s, font=f, fill=fill, anchor=anchor)
        return
    c = tuple(int(b + (t - b) * alpha) for t, b in zip(fill, base))
    d.text(xy, s, font=f, fill=c, anchor=anchor)


def overlay(img, box, color, alpha):
    o = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(o).rounded_rectangle(box, radius=0 if box == (0, 0, W, H) else 18, fill=color + (int(255 * alpha),))
    return Image.alpha_composite(img.convert("RGBA"), o).convert("RGB")


def fill_frame(path):
    im = Image.open(path).convert("RGB")
    s = max(W / im.width, H / im.height)
    im = im.resize((int(im.width * s + 0.5), int(im.height * s + 0.5)), Image.LANCZOS)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    return im.crop((x, y, x + W, y + H))


def card(lines, t, dur):
    """dark title card; lines: (appear time, text, font, colour, y)"""
    img = Image.new("RGB", (W, H), DEEP)
    d = ImageDraw.Draw(img)
    for t_in, s, f, c, y in lines:
        a = ease((t - t_in) / 0.6)
        text(d, (90, y + 20 * (1 - a)), s, f, c, alpha=a, base=DEEP)
    return img


def intro(t):
    return card([(-1.0, "QUICK GAME", font("bold", 26), GOLD, 190),
                 (-1.0, "Normal or aggressive?", font("head", 84), WHITE, 235),
                 (1.6, "Three real drivers, 10 seconds each. You decide.", font("body", 34), PINK, 370),
                 (3.0, "What would you look at?", font("bold", 30), WHITE, 470),
                 (3.6, "speed  ·  distance to the car ahead  ·  braking  ·  lane changes", font("body", 30), PINK, 515)],
                t, 6)


def round_title(k, t):
    return card([(0.0, f"DRIVER {k + 1} OF {len(ROUNDS)}", font("bold", 26), GOLD, 280),
                 (0.2, "Watch closely.", font("head", 72), WHITE, 325)], t, 2)


def clip_frame(fr, sec, k, t, ps):
    img = fill_frame(fr)
    img = overlay(img, (30, 28, 330, 82), (0, 0, 0), 0.55)
    d = ImageDraw.Draw(img)
    d.text((52, 41), f"DRIVER {k + 1}  ·  motorway", font=font("bold", 24), fill=WHITE)
    left = max(0, 10 - int(t))
    img = overlay(img, (W - 150, 28, W - 30, 82), (0, 0, 0), 0.55)
    d = ImageDraw.Draw(img)
    d.text((W - 90, 55), f"{left} s", font=font("bold", 28), fill=GOLD, anchor="mm")
    i = min(int(t), len(ps) - 1)
    spd, gap = ps["speed_kmh"].iloc[i], ps["gap_m"].iloc[i]
    img = overlay(img, (30, H - 170, 520, H - 40), (0, 0, 0), 0.6)
    d = ImageDraw.Draw(img)
    d.text((55, H - 155), "SPEED", font=font("bold", 18), fill=PINK)
    d.text((55, H - 130), f"{spd:.0f} km/h", font=font("bold", 50), fill=WHITE)
    d.text((290, H - 155), "GAP TO CAR AHEAD", font=font("bold", 18), fill=PINK)
    d.text((290, H - 130), f"{gap:.0f} m" if np.isfinite(gap) else "no car seen", font=font("bold", 50 if np.isfinite(gap) else 34),
           fill=WHITE)
    d.rectangle((0, H - 8, int(W * min(t / 10, 1)), H), fill=GOLD)
    return img


def countdown(last, t):
    img = last.filter(ImageFilter.GaussianBlur(6))
    img = overlay(img, (0, 0, W, H), DEEP, 0.72)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 230), "Normal or aggressive?", font=font("head", 64), fill=WHITE, anchor="mm")
    n = 3 - int(t)
    pulse = 1 - (t % 1)
    f = font("bold", int(150 + 60 * pulse))
    d.text((W // 2, 420), str(max(n, 1)), font=f, fill=GOLD, anchor="mm")
    return img


def reveal(last, t, label, score, verdict):
    img = last.filter(ImageFilter.GaussianBlur(8))
    img = overlay(img, (0, 0, W, H), DEEP, 0.8)
    idx = "aggressive" if score >= REF_CUTOFFS[1] else "normal"
    for j, (who, val, sub, t_in) in enumerate((("THE DATASET SAYS", label, "label for the whole trip", 0.0),
                                               ("MY INDEX SAYS", idx, f"score {score:.1f} / 100  (aggressive from {REF_CUTOFFS[1]})",
                                                1.3))):
        a = ease((t - t_in) / 0.5)
        if a <= 0:
            continue
        x = 90 + j * 560 - int(60 * (1 - a))
        img = overlay(img, (x, 120, x + 520, 360), (255, 255, 255), 0.08 + 0.04 * a)
        d = ImageDraw.Draw(img)
        d.text((x + 30, 145), who, font=font("bold", 22), fill=PINK)
        d.text((x + 30, 185), val.upper(), font=font("bold", 64), fill=COL[val])
        d.text((x + 30, 285), sub, font=font("body", 22), fill=PINK)
    d = ImageDraw.Draw(img)
    for j, line in enumerate(verdict):
        a = ease((t - 2.8 - 0.5 * j) / 0.5)
        text(d, (90, 420 + 52 * j), line, font("head" if j == len(verdict) - 1 else "body", 34 if j == len(verdict) - 1 else 30),
             WHITE, alpha=a, base=(40, 20, 25))
    return img


def outro(t):
    return card([(0.0, "Same road. Similar driving. Opposite answers.", font("head", 52), WHITE, 230),
                 (1.8, "What makes a driver aggressive,", font("body", 36), PINK, 340),
                 (2.4, "and how do we measure it fairly?", font("body", 36), PINK, 390),
                 (4.0, "That is this project.", font("bold", 36), GOLD, 480)], t, 7)


def build_helpers(tmp):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video")
    out = {}
    for name in ("frames", "encode"):
        exe = os.path.join(tmp, name)
        subprocess.run(["swiftc", "-O", os.path.join(here, f"{name}.swift"), "-o", exe], check=True, capture_output=True)
        out[name] = exe
    return out


def main(out):
    warnings.simplefilter("ignore")
    info = trip_info()
    ps_all = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    win = pd.read_csv(os.path.join(DATA_DIR, "clean", "windows_uah.csv.gz"))
    win["score"] = reference_score(win[TERM_COLS].to_numpy())
    tmp = tempfile.mkdtemp()
    exe = build_helpers(tmp)
    frames_dir = os.path.join(tmp, "out")
    os.makedirs(frames_dir)
    n = [0]

    def put(img):
        img.save(os.path.join(frames_dir, f"{n[0]:06d}.jpg"), quality=92)
        n[0] += 1

    for i in range(6 * FPS):
        put(intro(i / FPS))
    for k, r in enumerate(ROUNDS):
        tr = info[r["trip"]]
        w = win[(win["vid"] == r["trip"]) & (np.isclose(win["t0"], r["t0"], atol=0.05))].iloc[0]
        ps = ps_all[(ps_all["vid"] == r["trip"]) & (ps_all["t"] >= r["t0"] - 0.05)].head(11)
        src = os.path.join(tmp, f"clip{k}")
        subprocess.run([exe["frames"], tr["video"], f"{r['t0'] + tr['delay']:.2f}", "10", str(FPS), src, str(W)], check=True,
                       capture_output=True)
        clip = sorted(os.path.join(src, f) for f in os.listdir(src))
        for i in range(2 * FPS):
            put(round_title(k, i / FPS))
        last = None
        for i, fr in enumerate(clip):
            last = clip_frame(fr, i / FPS, k, i / FPS, ps)
            put(last)
        for i in range(3 * FPS):
            put(countdown(last, i / FPS))
        for i in range(int(8.5 * FPS)):
            put(reveal(last, i / FPS, w["label"], w["score"], r["verdict"]))
        print(f"driver {k + 1}: label {w['label']}, index {w['score']:.1f}", flush=True)
    for i in range(7 * FPS):
        put(outro(i / FPS))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    subprocess.run([exe["encode"], frames_dir, str(FPS), out], check=True)
    poster = os.path.splitext(out)[0] + "_poster.png"
    intro(5.9).save(poster)
    shutil.rmtree(tmp)
    print("written", out, n[0] / FPS, "s; poster", poster)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "26-10-2026",
                                                                 "motivation_video.mp4")))
    main(p.parse_args().out)
