"""Render the pipeline as four numbered panels, for the README hero (4:3) and the other shapes.

Everything drawn comes from a board run of smoke_app.py (frames.jsonl and
run.json); only the source frames are re-read here:

  1  the model's input: the frame scaled into the square tensor, top-left, padded
     with black, as qtimlvconverter builds it
  2  every box the NPU and qtimlpostprocess pass (20% floor), with its score
  3  the boxes the rule counts: over the class's level and inside the zone
  4  the decision: the app's overlay (overlay.py), drawn at panel size from the same
     logged frame, with the zone's timer and the alert

Brand v4: boxes and labels are the studio brand's fine.Overlay (smoke azure and fire pink in
panel 2, amber while the zone counts and red at the alert in panel 3), the step tags are ink
plates, portrait shapes sit on the tall ground with the title's key word in copper, and the
corner bug sits on the footage (BugShade, so it never flickers).

    .venv/bin/python scripts/render_hero.py --run results/eval/runs/5622766 \
        --clip ~/Datasets/smoke-fire-stock/h264/5622766.mp4 --start 8 --end 22 -o images/hero.mp4

--shape 16x9, 4x5 or 9x16 re-composes the wall for YouTube, feeds and Reels (media/hero-<shape>.mp4).

The README's GIF is the first 6 s of that clip, with the state colors kept in its palette:

    scripts/hero_gif.sh
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brand_tokens as T  # noqa: E402
import fine as F  # noqa: E402
import overlay  # noqa: E402
import typo  # noqa: E402
from fire_rules import overlap  # noqa: E402
from replay import load_frames  # noqa: E402

# the arm64 build: an x86_64 ffmpeg under Rosetta can hang on Apple Silicon
FFMPEG = os.environ.get("FFMPEG") or next((p for p in ("/opt/homebrew/bin/ffmpeg",) if os.path.exists(p)), "ffmpeg")

W, H, G = 1440, 1080, 12
CW, CH = (W - 3 * G) // 2, (H - 3 * G) // 2
# Each shape re-composes the 2x2 wall: canvas, the wall's top-left, panel size, and for the
# portrait shapes a headline above and a line below (9:16 inside the safe zone: x 60-940,
# y 220-1480).
SHAPES = {
    "4x3": dict(W=1440, H=1080, x0=12, y0=12, cw=702, ch=522, head=None),
    "16x9": dict(W=1920, H=1080, x0=12, y0=12, cw=942, ch=522, head=None),
    "4x5": dict(W=1080, H=1350, x0=12, y0=200, cw=522, ch=480, head=(60, 52, 64, 30, 1222)),
    "9x16": dict(W=1080, H=1920, x0=60, y0=390, cw=434, ch=500, head=(60, 236, 64, 30, 1406)),
}
LABELS = ["What the NPU sees", "Every box it finds", "Boxes that count", "Persistence, then alert"]
TAG = 28                                   # the step tag's text, px (0.8 of it on narrow panels)
CLASS = {"smoke": F.AZURE, "fire": F.PINK}  # panel 2: the footage set's first two classes
SEED = 4                                   # the project's ground seed (media/brand.json)


def cover(img, w, h):
    """Scale to fill w x h, crop the center (fixed framing for the whole clip)."""
    s = max(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y:y + h, x:x + w], s, x, y


def to_panel(box, fw, fh, s, ox, oy):
    x, y, w, h = box
    return (x * fw * s - ox, y * fh * s - oy, (x + w) * fw * s - ox, (y + h) * fh * s - oy)


def set_shape(name):
    """Point the module's panel size and tag size at one shape."""
    global W, H, CW, CH, TAG
    sp = SHAPES[name]
    W, H, CW, CH = sp["W"], sp["H"], sp["cw"], sp["ch"]
    TAG = 28 if CW >= 600 else 23
    return sp


def tag(img, n, text):
    """The numbered step tag: an ink plate at the panel's bottom left, the number and the
    step in bone (the number in secondary text)."""
    d = ImageDraw.Draw(img)
    pad, x0 = round(TAG * 0.5), 14
    nw = typo.width(str(n), "ExtraBold", TAG)
    tw = typo.width(text, "SemiBold", TAG)
    h = round(TAG * typo.CAP) + 2 * pad
    y0 = CH - 14 - h
    d.rectangle((x0, y0, x0 + pad + nw + round(TAG * 0.45) + tw + pad, y0 + h), fill=T.INK)
    base = y0 + pad + round(TAG * typo.CAP)
    typo.put(d, (x0 + pad, base), str(n), "ExtraBold", TAG, fill=T.TEXT_2)
    typo.put(d, (x0 + pad + nw + round(TAG * 0.45), base), text, "SemiBold", TAG, fill=T.TEXT)
    return (x0, y0, x0 + pad + nw + round(TAG * 0.45) + tw + pad, y0 + h)


def boxes(panel, dets, fw, fh, s, ox, oy, colour, labels=4):
    """The boxes drawn with the brand's overlay on a panel (Pillow RGB): colour(det) gives each
    box's color; the highest-scored `labels` of those mostly inside the panel get an ink label
    flush on their box. The step tag's corner is kept clear."""
    o = F.Overlay(panel, s=STROKE)
    tg = (0, CH - 90, min(560, CW), 90)
    o.keep_clear(tg)
    off = F.BOX / 2 * o.s
    k = 0
    for d in sorted(dets, key=lambda q: -q["score"]):
        x1, y1, x2, y2 = to_panel(d["box"], fw, fh, s, ox, oy)
        b = (x1, y1, x2 - x1, y2 - y1)
        o.box(b, colour(d))
        if k < labels and overlay.shown(b, 0, 0, CW, CH) >= 0.5:      # a box the panel's crop cut off keeps no label
            k += 1
            o.chip(b[0] - off, b[1] - off, f"{d['label'].capitalize()} {d['score']:.2f}", box=b)
    return o.render()


def scene(rec, cfg, zones, fw, fh, s, ox, oy, full):
    """The overlay's scene for one logged frame, in panel coordinates."""
    def pbox(b):
        x1, y1, x2, y2 = to_panel(b, fw, fh, s, ox, oy)
        return (x1 / CW, y1 / CH, (x2 - x1) / CW, (y2 - y1) / CH)
    zs = []
    for zrec, poly in zip(rec["zones"], zones):
        zs.append(dict(zrec, poly=[((x * fw * s - ox) / CW, (y * fh * s - oy) / CH) for x, y in poly],
                       full_frame=poly == full))
    dets = []
    for d in rec["dets"]:
        level = cfg["fire_conf"] if d["label"] == "fire" else cfg["smoke_conf"]
        inside = [zr for zr, poly in zip(rec["zones"], zones) if overlap(d["box"], poly) >= cfg["min_overlap"]]
        counted = d["score"] >= level and bool(inside)
        zstate = max((zr["state"] for zr in inside), key=["clear", "counting", "alert"].index, default="clear")
        dets.append({"label": d["label"], "score": d["score"], "box": pbox(d["box"]), "counted": counted,
                     "zone_state": "counting" if counted and zstate == "clear" else zstate})
    return {"t": rec["t"], "dets": dets, "zones": zs}


def model_input(frame, size, panel_w, panel_h):
    """The square tensor as qtimlvconverter fills it: fit, top-left, black padding."""
    r = min(size / frame.shape[1], size / frame.shape[0])
    sq = np.zeros((size, size, 3), np.uint8)
    nw, nh = round(frame.shape[1] * r), round(frame.shape[0] * r)
    sq[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    side = panel_h - 40 if panel_h <= panel_w else min(panel_w - 40, panel_h - 110)  # portrait: tag clear
    out = np.full((panel_h, panel_w, 3), T.INK[::-1], np.uint8)
    x0, y0 = (panel_w - side) // 2, 20 if panel_h <= panel_w else (panel_h - 70 - side) // 2
    out[y0:y0 + side, x0:x0 + side] = cv2.resize(sq, (side, side), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + side, y0 + side), T.bgr(T.LINE), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--input-size", type=int, default=640)
    ap.add_argument("--shape", choices=list(SHAPES), default="4x3")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    sp = set_shape(a.shape)
    with open(os.path.join(a.run, "run.json")) as f:
        run = json.load(f)
    cfg = run["rule"]
    zones = [[tuple(p) for p in poly] for poly in cfg["zones"].values()]
    frames = load_frames(a.run)   # alert zones named by the alert's own cause
    src = cv2.VideoCapture(os.path.expanduser(a.clip))
    full = [(0, 0), (1, 0), (1, 1), (0, 1)]
    fps = src.get(cv2.CAP_PROP_FPS) or 30
    i0 = int(a.start * fps)
    i1 = min(len(frames), int(a.end * fps) if a.end else len(frames))
    src.set(cv2.CAP_PROP_POS_FRAMES, i0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "20",
                            "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    global STROKE
    STROKE = max(0.6, max(CW, CH) / 1100)              # fine.Overlay's scale on a panel: 15 px labels on 702 px
    if sp["head"]:                                      # headline and footer on the tall ground, drawn once
        hx, hy, ts, ss, fy = sp["head"]
        im = T.ground((W, H), "tall", seed=SEED)
        d = ImageDraw.Draw(im)
        typo.put(d, (hx, hy), "How it decides", "ExtraBold", ts, anchor="lc", spans=[(7, 14, T.ACCENT)])
        typo.put(d, (hx, hy + int(ts * 1.3)), "Four steps from a board run", "SemiBold", ss, fill=T.TEXT_2, anchor="lc")
        typo.put(d, (hx, fy + 14), "Boxes and alert from the board's own log.", "SemiBold", 28, fill=T.TEXT_2, anchor="lc")
        typo.put(d, (hx, fy + 50), "Clip: Pexels.", "SemiBold", 28, fill=T.TEXT_2, anchor="lc")
        if a.shape == "9x16":                            # inside the safe zone, on the footer's right
            T.mark_at(im, 940, 1478)
        else:
            T.mark_at(im, W - hx, fy + 70)
        header = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    shade = T.BugShade()
    state_col = lambda d: {"alert": F.ALERT}.get(rec["zones"][0]["state"], F.WARN)   # noqa: E731
    for i in range(i0, i1):
        ok, frame = src.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]
        rec = frames[i]
        canvas = np.full((H, W, 3), T.INK[::-1], np.uint8)
        if sp["head"]:
            canvas[:] = header
        p1 = model_input(frame, a.input_size, CW, CH)
        p2, s, ox, oy = cover(frame, CW, CH)
        clean = Image.fromarray(cv2.cvtColor(p2, cv2.COLOR_BGR2RGB))
        counted = [x for x in rec["dets"]
                   if x["score"] >= (cfg["fire_conf"] if x["label"] == "fire" else cfg["smoke_conf"])
                   and any(overlap(x["box"], z) >= cfg["min_overlap"] for z in zones)]
        ims = [Image.fromarray(cv2.cvtColor(p1, cv2.COLOR_BGR2RGB)),
               boxes(clean, rec["dets"], fw, fh, s, ox, oy, lambda d: CLASS[d["label"]]),
               boxes(clean, counted, fw, fh, s, ox, oy, state_col),
               overlay.draw(clean, scene(rec, cfg, zones, fw, fh, s, ox, oy, full), s=STROKE, tags=False,
                            labels=3, clear=(0, CH - 90, min(560, CW), 90))]
        panels = []
        for n, im in enumerate(ims, 1):
            tag(im, n, LABELS[n - 1])
            panels.append(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        for k, p in enumerate(panels):
            x, y = sp["x0"] + (k % 2) * (CW + G), sp["y0"] + (k // 2) * (CH + G)
            canvas[y:y + CH, x:x + CW] = p
        if not sp["head"]:                               # landscape walls: the corner bug on step 4's footage
            pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            T.paste_bug(pil, colour=shade(pil))
            canvas = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    enc.wait()
    print(a.out, f"frames {i0}-{i1}")


if __name__ == "__main__":
    main()
