"""Video reels for the guide's media, drawn from the board's own logs.

  catches      real fires and smoke: a few seconds around each alert, with the app's overlay
  fools        bait that the model reads as smoke or fire, and what the rule did with it
  walkthrough  the flicker test: the overlay, the rule's steps (each word in its state color)
               and a timeline with a playhead, the zone's states as bands behind it

catches and fools decide every logged frame under the shipped rule (fire alone 8 s, smoke
alone 10 s), so the overlay shows what the app now does; the detections are the board's.
--shape picks 16x9, 4x3, 4x5 or 9x16; each is re-composed (see SHAPES), 9x16 inside the safe zone.
Brand v4: the overlay is overlay.py (the studio brand's fine.Overlay), captions are ink plates
with a small state square, portrait shapes and the walkthrough sit on a brand ground with the
headline's key word in copper, and the timeline strip draws fire in copper and smoke in bone.
Clips marked "eval only" in test-data/SOURCES.md never appear.

    .venv/bin/python scripts/render_reel.py catches --clips ~/Datasets/smoke-fire-stock/h264 --shape 16x9 -o media/reel-catches-16x9.mp4
    .venv/bin/python scripts/render_reel.py fools --clips ~/Datasets/smoke-fire-stock/h264 --shape 9x16 -o media/reel-fools-9x16.mp4
    .venv/bin/python scripts/render_reel.py walkthrough --clips ~/Datasets/smoke-fire-stock/h264 --shape 4x5 -o media/reel-walkthrough-4x5.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brand_tokens as T  # noqa: E402
import hud as hudmod  # noqa: E402
import overlay  # noqa: E402
import typo  # noqa: E402
from render_stills import scene  # noqa: E402
from replay import load_cfg, load_frames, rescore_frames  # noqa: E402

ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "results", "eval", "runs")
FFMPEG = os.environ.get("FFMPEG") or next((p for p in ("/opt/homebrew/bin/ffmpeg",) if os.path.exists(p)), "ffmpeg")
FPS = 30
SHIPPED = ["fire_alone_s=8", "smoke_alone_s=10"]
EVAL_ONLY = {"39181393", "4116863", "41196020", "41456712"}
SEG_S = 4.5

def font(w, size):
    return ImageFont.truetype(T.FONT[w], size)

# (clip, title, line, state): state colors the caption bar as the overlay does
CATCHES = [
    ("5622766", "House fire", "Fire with smoke beside it: alert after 3 s", "alert"),
    ("7533265", "Forest fire", "Fire with smoke beside it: alert after 3 s", "alert"),
    ("10029955", "Burning building, from a drone", "Alert after 3 s", "alert"),
    ("15184523", "Grass fire", "Alert after 3 s", "alert"),
    ("5423095", "Burning slash piles", "Small flames: alert after 6.2 s", "alert"),
    ("29702250", "Smoke over a forest", "Smoke with a little fire: alert after 5 s", "alert"),
    ("4028453", "Black smoke plume", "Smoke alone: alert after 10 s", "alert"),
]
FOOLS = [
    ("41024231", "Steam", "Read as smoke: still a false alert", "alert"),
    ("34663220", "Fog", "Read as smoke, up to 0.81: no alert", "quiet"),
    ("31794185", "Dust", "Read as smoke, up to 0.93: no alert", "quiet"),
    ("4208220", "Flashing traffic light", "Read as fire, up to 0.74: no alert", "quiet"),
    ("32243438", "Welding", "The orange vest reads as fire: no alert", "quiet"),
    ("2004881", "Lava lamp", "Fire for a moment: no alert", "quiet"),
    ("10256007", "Headlights at night", "Fire for a moment: no alert", "quiet"),
]
HEADLINE = {"catches": ("Real fires it caught", "caught"), "fools": ("What fools it", "fools")}
SEED = 4                                   # the project's ground seed (media/brand.json)
STATE = {"alert": T.ALERT, "quiet": T.OK, "counting": T.WARN}


class Writer:
    def __init__(self, path, w, h):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.p = subprocess.Popen([FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "4", "-crf", "19",
                                   "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                                  stdin=subprocess.PIPE)
        self.n = 0

    def put(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def frames_at(path, idx):
    """Yield the source frames at the given indices (non-decreasing), decoding once."""
    cap = cv2.VideoCapture(path)
    cur, frame = -1, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx[0]))
    cur = max(0, idx[0]) - 1
    for i in idx:
        while cur < i:
            ok, f = cap.read()
            if not ok:
                break
            frame, cur = f, cur + 1
        yield frame


def window(frames, events, fps):
    """The segment to show: the alert and the seconds before it, or the best-scored moment."""
    n = len(frames)
    alerts = [e for e in events if e["event"] == "alert"]
    if alerts:
        c = alerts[0]["frame"] - 1
        a, b = c - 3.5 * fps, c + 1.0 * fps
    else:
        c = max(range(n), key=lambda k: max([d["score"] for d in frames[k]["dets"]], default=0))
        a, b = c - 2.5 * fps, c + 2.0 * fps
    if a < 0:
        a, b = 0, b - a
    if b > n - 1:
        a, b = max(0, a - (b - n + 1)), n - 1
    return int(a), int(b)


def crop_x(frames, a, b):
    """Center (fraction) of a full-height square crop: on the fire boxes if there are any
    (they usually raise the alert), else on the smoke boxes."""
    for label in ("fire", "smoke"):
        xs = [d["box"][0] + d["box"][2] / 2 for r in frames[a:b + 1] for d in r["dets"]
              if d["label"] == label and d["score"] >= 0.35]
        if xs:
            return float(np.median(xs))
    return 0.5


def crop_scene(sc, x0, wf):
    """A scene in the coordinates of the crop [x0, x0 + wf] x [0, 1]."""
    dets = []
    for d in sc["dets"]:
        x, y, w, h = d["box"]
        l, r = max(x, x0), min(x + w, x0 + wf)
        if r - l <= 0.002:
            continue
        dets.append(dict(d, box=((l - x0) / wf, y, (r - l) / wf, h)))
    return dict(sc, dets=dets)


# Each shape re-composed, not letterboxed: the video window (x, y, w, h) gets a crop of the
# source with that aspect, centered on the boxes, and the overlay is drawn at the window's size.
# head: (x, y, title px, sub px) of the headline; cap: "overlay" (a card on the video, bottom
# left) or (x, y, right edge) of the caption under the video. 9:16 keeps every caption, label
# and the subject inside the platforms' safe zone: x 60-940, y 220-1480.
SHAPES = {
    "16x9": dict(W=1920, H=1080, video=(0, 0, 1920, 1080), head=None, cap="overlay"),
    "4x3": dict(W=1440, H=1080, video=(0, 0, 1440, 1080), head=None, cap="overlay"),
    "4x5": dict(W=1080, H=1350, video=(0, 250, 1080, 810), head=(60, 64, 72, 34), cap=(60, 1100, 1020)),
    "9x16": dict(W=1080, H=1920, video=(60, 410, 880, 880), head=(60, 236, 72, 34), cap=(60, 1316, 940)),
}
SAFE = (60, 220, 940, 1480)          # 9:16: x0, y0, x1, y1 of the safe zone
# The mark on the ground: 4:5 under the caption, 9:16 on the safe line inside the safe zone;
# 16:9 and 4:3 are full-bleed footage and get the corner bug.
MARK = {"4x5": (1020, 1300), "9x16": (940, 1478)}
_GROUNDS = {}


def ground(w, h, name="tall"):
    """The brand ground for a shape, rendered once (BGR)."""
    if (w, h, name) not in _GROUNDS:
        _GROUNDS[(w, h, name)] = np.asarray(T.ground((w, h), name, seed=SEED))[:, :, ::-1].copy()
    return _GROUNDS[(w, h, name)]


def fit(d, text, weight, size, width):
    """The size, or smaller until `text` fits in `width` px (Montserrat through typo)."""
    while typo.width(text, weight, size) > width and size > 18:
        size -= 2
    return size


def window_view(frame, sc, cx, w, h, clock):
    """The source cropped to the window's aspect around cx, resized, with the overlay."""
    fh, fw = frame.shape[:2]
    ar = w / h
    if ar < fw / fh - 1e-3:
        wf = fh * ar / fw                                   # crop width, as a fraction
        x0 = min(max(0.0, cx - wf / 2), 1 - wf)
        frame = frame[:, int(x0 * fw):int(x0 * fw) + int(round(fh * ar))]
        sc = crop_scene(sc, x0, wf)
    v = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    img = overlay.draw(Image.fromarray(v[:, :, ::-1]), sc, clock=clock, s=max(0.65, w / 1600))
    return np.asarray(img)[:, :, ::-1]


def swatch(d, x, base, size, colour):
    """The small state square before a caption's title, on its capitals."""
    q = round(size * 0.42)
    cy = base - typo.CAP * size / 2
    d.rectangle((x, round(cy - q / 2), x + q - 1, round(cy - q / 2) + q - 1), fill=colour)
    return q + round(size * 0.4)


def caption(d, shape, title, line, state, img_h):
    """The clip's caption: an ink plate on the footage (16:9, 4:3), or text on the ground
    under the video (4:5, 9:16). A small square gives the state the overlay ends on."""
    sp = SHAPES[shape]
    if sp["cap"] == "overlay":
        ts, ls = 46, 32
        q = round(ts * 0.42) + round(ts * 0.4)
        w = 36 + max(q + typo.width(title, "Bold", ts), typo.width(line, "SemiBold", ls)) + 36
        x1, y2 = 72, img_h - 72
        y1 = y2 - 136
        d.rectangle((x1, y1, x1 + w, y2), fill=T.INK)
        base = y1 + 26 + round(typo.CAP * ts)
        dx = swatch(d, x1 + 36, base, ts, STATE[state])
        typo.put(d, (x1 + 36 + dx, base), title, "Bold", ts, fill=T.TEXT)
        typo.put(d, (x1 + 36, y1 + 100 + round(typo.CAP * ls) // 2), line, "SemiBold", ls, fill=T.TEXT_2)
    else:
        x, y, right = sp["cap"]
        ts = fit(d, title, "Bold", 54, right - x - 40)
        ls = fit(d, line, "SemiBold", 36, right - x)
        base = y + 4 + round(typo.CAP * ts)
        dx = swatch(d, x, base, ts, STATE[state])
        typo.put(d, (x + dx, base), title, "Bold", ts, fill=T.TEXT)
        typo.put(d, (x, y + 92 + round(typo.CAP * ls)), line, "SemiBold", ls, fill=T.TEXT_2)


def headline(d, shape, text, sub, key=None):
    x, y, ts, ss = SHAPES[shape]["head"]
    spans = [(text.index(key), text.index(key) + len(key), T.ACCENT)] if key else ()
    typo.put(d, (x, y), text, "ExtraBold", ts, anchor="lc", spans=spans)
    typo.put(d, (x, y + int(ts * 1.3)), sub, "SemiBold", ss, fill=T.TEXT_2, anchor="lc")


def reel(kind, clips_dir, out, shape):
    items = CATCHES if kind == "catches" else FOOLS
    sp = SHAPES[shape]
    W, H = sp["W"], sp["H"]
    vx, vy, vw, vh = sp["video"]
    wr = Writer(out, W, H)
    shade = T.BugShade()
    for cid, title, line, state in items:
        shade.reset()
        assert cid not in EVAL_ONLY, cid
        run = os.path.join(RUNS, cid)
        cfg = json.load(open(os.path.join(run, "run.json")))["rule"]
        cfg.update(fire_alone_s=8.0, smoke_alone_s=10.0)
        frames, events = rescore_frames(run, load_cfg(run, SHIPPED))
        src = os.path.join(os.path.expanduser(clips_dir), f"{cid}.mp4")
        fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS)
        a, b = window(frames, events, fps)
        n_out = int(SEG_S * FPS)
        idx = [min(b, a + int(round(k * fps / FPS))) for k in range(n_out)]
        cx = crop_x(frames, a, b)
        plate = None                                    # decided on the clip's first frame, kept for the clip
        for i, frame in zip(idx, frames_at(src, idx)):
            rec = frames[i]
            img = ground(W, H).copy() if sp["head"] else np.zeros((H, W, 3), np.uint8)
            img[vy:vy + vh, vx:vx + vw] = window_view(frame, scene(rec, cfg), cx, vw, vh, hudmod.clock_text(rec["t"]))
            pil = Image.fromarray(img[:, :, ::-1])
            d = ImageDraw.Draw(pil)
            if sp["head"]:
                headline(d, shape, HEADLINE[kind][0], "Board log, Qualcomm IQ-9075 NPU", HEADLINE[kind][1])
            caption(d, shape, title, line, state, H)
            if MARK.get(shape):
                T.mark_at(pil, *MARK[shape])
            else:                                       # full-bleed footage: the corner bug,
                if plate is None:                       # on an ink plate where the corner is busy
                    plate = overlay.busy(pil) > overlay.BUSY
                if plate:
                    overlay.plate_bug(pil)
                else:
                    T.paste_bug(pil, colour=shade(pil))
            wr.put(np.asarray(pil)[:, :, ::-1])
        print(f"{cid}: frames {a}-{b} of {len(frames)}, {'alert' if any(e['event'] == 'alert' for e in events) else 'quiet'}")
    wr.close()
    print(out, f"{wr.n / FPS:.1f} s")


STEPS = {"suspect": ("Suspect", "Fire seen: the timer starts", T.WARN),
         "dismissed": ("Dismissed", "A 1 s flicker never fills the window", T.OK),
         "alert": ("Alert", "Fire in 70% of the last 3 s", T.ALERT),
         "clear": ("Clear", "Nothing seen for 10 s", T.OK)}


WALK = {   # video window, the current step's card (x, y, right edge or "overlay"), the strip
    "4x3": dict(W=1440, H=1080, video=(0, 0, 1440, 760), head=None, step="overlay", strip=(0, 760, 1440, 320)),
    "4x5": dict(W=1080, H=1350, video=(0, 200, 1080, 608), head=(60, 50, 60, 30), step=(60, 836, 1020),
                strip=(0, 1010, 1080, 340)),
    "9x16": dict(W=1080, H=1920, video=(60, 410, 880, 495), head=(60, 236, 60, 30), step=(60, 930, 940),
                 strip=(60, 1100, 880, 370)),
}


def strip_image(w, h, d, rule, speed, bg):
    """The timeline drawn once at w x h on bg (the canvas's ground under it, BGR), darkened
    toward ink so copper and bone lines hold on any part of the ground: frames with fire and
    smoke in the window, the 70% line, seconds. The zone's state is a band behind them over
    the plot's full height (brand round 5, layouts._bands): amber "Suspect" while the timer
    runs, red "Fire alert" until it clears, every band with its word (a narrow one's a row
    lower); the data keeps under the lowest word. Returns the image (BGR), t -> x, and the
    plot's y range and a mask of the band words (the playhead passes under them)."""
    import charts as C
    import layouts as L
    t0, tt = d[0, 0], d[:, 0] - d[0, 0]
    T_end = tt[-1]
    small = w < 1200
    u = 0.7 if small else 0.8                          # the band words: 30 px per chart unit
    X0, X1 = (100 if small else 150), w - 24
    Y0, Y1 = 50, h - 66
    head = round(30 * u * 0.72 + 6 * u + 26 * u)       # a row for the bands' words above the data
    xt = lambda t: X0 + (X1 - X0) * t / T_end
    yv = lambda v: Y1 - (Y1 - Y0 - head) * v
    ink = np.array(T.INK[::-1], np.float32)
    im = Image.fromarray((bg.astype(np.float32) * 0.3 + ink * 0.7).astype(np.uint8)[:, :, ::-1])
    spec = {1: ("warn", "Suspect"), 2: ("alert", "Fire alert")}
    # every band carries its word; the alert's first, so a narrow band's word moves a row lower
    bands = sorted(C.runs(tt, d[:, 7].astype(int), spec), key=lambda r: r[2] != "alert")
    bare = im.copy()                                   # the same bands without their words: the diff is where
    L._bands(bare, [b[:3] + (None,) for b in bands], xt, Y0, Y1, u)   # the words and plates sit
    L._bands(im, bands, xt, Y0, Y1, u)
    words = np.any(np.asarray(im) != np.asarray(bare), axis=2)
    head = max(head, int(np.nonzero(words.any(axis=1))[0].max()) - Y0 + 8)   # a word a row lower: the data drops under it
    s = ImageDraw.Draw(im)
    s.line((X0, Y1, X1, Y1), fill=T.HAZE, width=2)
    for k in range(21):
        xa = X0 + k * (X1 - X0) / 21
        s.line((xa, yv(rule.min_fraction), xa + (X1 - X0) / 42, yv(rule.min_fraction)), fill=T.HAZE, width=2)
    for col, c in ((6, T.TEXT), (5, T.ACCENT)):
        s.line([(xt(a), yv(b)) for a, b in zip(tt, d[:, col])], fill=c, width=4)
    fs, fsb = font("SemiBold", 20 if small else 22), font("Bold", 20 if small else 22)
    s.text((X0 - 12, Y0), "frames", font=fs, fill=T.TEXT_2, anchor="ra")
    if yv(rule.min_fraction) - Y0 >= 70:                # room for the second line above the 70% label
        s.text((X0 - 12, Y0 + 24), "with it", font=fs, fill=T.TEXT_2, anchor="ra")
    s.text((X0 - 12, yv(rule.min_fraction)), "70%", font=fsb, fill=T.TEXT_2, anchor="rm")
    for sec in range(0, int(T_end) + 1, 10 if small else 5):
        s.text((xt(sec), Y1 + 16), f"{sec} s", font=fs, fill=T.TEXT_2, anchor="ma")
    s.text((X1, Y0 - 12), "fire", font=fsb, fill=T.ACCENT, anchor="rs")
    s.text((X1 - 60, Y0 - 12), "smoke", font=fsb, fill=T.TEXT, anchor="rs")
    s.text((X0, Y0 - 12), f"Played at {speed:g}x", font=fs, fill=T.TEXT_2, anchor="ls")
    return np.asarray(im)[:, :, ::-1].copy(), xt, (Y0 - 8, Y1 + 8), words


def walkthrough(clips_dir, out, shape="16x9", speed=1.5):
    if shape != "16x9":
        return walkthrough_shape(clips_dir, out, shape, speed)
    from render_timeline import collect
    run = os.path.join(ROOT, "results", "flicker")
    cfg = json.load(open(os.path.join(run, "run.json")))["rule"]
    frames = load_frames(run)
    d, events, rule, _ = collect(run, [])
    t0 = d[0, 0]
    ev = [(e["t"] - t0, e["event"]) for e in events]
    src = os.path.join(os.path.expanduser(clips_dir), "flicker_test.mp4")
    fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS)
    W, H, VW, VH = 1920, 1080, 1280, 720
    T_end = d[-1, 0] - t0
    base = ground(W, H, "low").copy()                 # the timeline strip on the ground under the video, drawn once
    strip, xt, (py0, py1), words = strip_image(W, H - VH, d, rule, speed, base[VH:])
    base[VH:] = strip
    n_out = int(T_end / speed * FPS)
    idx = [min(len(frames) - 1, int(round(k * speed * fps / FPS))) for k in range(n_out)]
    wr = Writer(out, W, H)
    ts, ls = 36, 24
    for i, frame in zip(idx, frames_at(src, idx)):
        rec = frames[i]
        t = rec["t"] - frames[0]["t"]
        img = base.copy()
        img[:VH, :VW] = window_view(frame, scene(rec, cfg), 0.5, VW, VH, hudmod.clock_text(rec["t"]))
        x = int(xt(t))
        cv2.line(img, (x, VH + py0), (x, VH + py1), T.TEXT[::-1], 3)
        img[VH:][words] = strip[words]                  # the band words stay over the playhead
        pil = Image.fromarray(img[:, :, ::-1])
        p = ImageDraw.Draw(pil)
        typo.put(p, (1320, 50), "The rule, step by step", "ExtraBold", 40, anchor="lc", spans=[(9, 22, T.ACCENT)])
        passed = [k for k, (te, _) in enumerate(ev) if te <= t]
        cur = passed[-1] if passed else -1
        for k, (te, name) in enumerate(ev):
            title, line, colour = STEPS[name]
            y = 130 + k * 112
            done = k <= cur
            if k == cur:
                p.rectangle((1320, y, 1880, y + 96), fill=T.INK)
            b = y + 14 + round(typo.CAP * ts)
            head = f"{te:.0f} s  "                      # the step's word in its state color once reached
            typo.put(p, (1348, b), head + title, "Bold", ts, fill=T.TEXT if done else T.HAZE,
                     spans=[(len(head), len(head) + len(title), colour)] if done else ())
            typo.put(p, (1348, y + 60 + round(typo.CAP * ls)), line, "SemiBold", ls, fill=T.TEXT_2 if done else T.HAZE)
        T.mark_at(pil, 1880, 690)                      # the ground under the step list
        wr.put(np.asarray(pil)[:, :, ::-1])
    wr.close()
    print(out, f"{wr.n / FPS:.1f} s", ev)


def walkthrough_shape(clips_dir, out, shape, speed):
    from render_timeline import collect
    run = os.path.join(ROOT, "results", "flicker")
    cfg = json.load(open(os.path.join(run, "run.json")))["rule"]
    frames = load_frames(run)
    d, events, rule, _ = collect(run, [])
    ev = [(e["t"] - d[0, 0], e["event"]) for e in events]
    src = os.path.join(os.path.expanduser(clips_dir), "flicker_test.mp4")
    fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS)
    sp = WALK[shape]
    W, H = sp["W"], sp["H"]
    vx, vy, vw, vh = sp["video"]
    sx, sy, sw, sh = sp["strip"]
    gname = "low" if shape == "4x3" else "tall"
    strip, xt, (py0, py1), words = strip_image(sw, sh, d, rule, speed, ground(W, H, gname)[sy:sy + sh, sx:sx + sw])
    T_end = d[-1, 0] - d[0, 0]
    n_out = int(T_end / speed * FPS)
    idx = [min(len(frames) - 1, int(round(k * speed * fps / FPS))) for k in range(n_out)]
    wr = Writer(out, W, H)
    for i, frame in zip(idx, frames_at(src, idx)):
        rec = frames[i]
        t = rec["t"] - frames[0]["t"]
        img = ground(W, H, gname).copy()
        img[vy:vy + vh, vx:vx + vw] = window_view(frame, scene(rec, cfg), 0.5, vw, vh, hudmod.clock_text(rec["t"]))
        img[sy:sy + sh, sx:sx + sw] = strip
        x = sx + int(xt(t))
        cv2.line(img, (x, sy + py0), (x, sy + py1), T.TEXT[::-1], 3)
        img[sy:sy + sh, sx:sx + sw][words] = strip[words]   # the band words stay over the playhead
        passed = [k for k, (te, _) in enumerate(ev) if te <= t]
        if passed:
            te, name = ev[passed[-1]]
            title, line, colour = STEPS[name]
            word = title
            title = f"{te:.0f} s  {title}"
        else:
            title, line, colour, word = "0 s  All clear", "Nothing seen yet", T.OK, "All clear"
        spans = [(len(title) - len(word), len(title), colour)]     # the step's word in its state color
        pil = Image.fromarray(img[:, :, ::-1])
        p = ImageDraw.Draw(pil)
        if sp["head"]:
            hx, hy, ts, ss = sp["head"]
            typo.put(p, (hx, hy), "The rule, step by step", "ExtraBold", ts, anchor="lc", spans=[(9, 22, T.ACCENT)])
            typo.put(p, (hx, hy + int(ts * 1.3)), "The flicker test, from the board's log", "SemiBold", ss,
                     fill=T.TEXT_2, anchor="lc")
        if sp["step"] == "overlay":                     # an ink plate on the video's bottom left
            ts, ls = 40, 28
            w = 32 + max(typo.width(title, "Bold", ts), typo.width(line, "SemiBold", ls)) + 32
            x1, y2 = 60, vy + vh - 50
            p.rectangle((x1, y2 - 116, x1 + w, y2), fill=T.INK)
            b = y2 - 116 + 18 + round(typo.CAP * ts)
            typo.put(p, (x1 + 32, b), title, "Bold", ts, fill=T.TEXT, spans=spans)
            typo.put(p, (x1 + 32, y2 - 46 + round(typo.CAP * ls)), line, "SemiBold", ls, fill=T.TEXT_2)
        else:
            x, y, right = sp["step"]
            ts = fit(p, title, "Bold", 50, right - x)
            ls = fit(p, line, "SemiBold", 34, right - x)
            b = y + 4 + round(typo.CAP * ts)
            typo.put(p, (x, b), title, "Bold", ts, fill=T.TEXT, spans=spans)
            typo.put(p, (x, y + 80 + round(typo.CAP * ls)), line, "SemiBold", ls, fill=T.TEXT_2)
        T.mark_at(pil, *{"4x3": (64, 1050), "4x5": (1020, 100), "9x16": (940, 303)}[shape])
        wr.put(np.asarray(pil)[:, :, ::-1])
    wr.close()
    print(out, f"{wr.n / FPS:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["catches", "fools", "walkthrough"])
    ap.add_argument("--clips", required=True)
    ap.add_argument("--shape", choices=list(SHAPES), default="16x9")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    if a.kind == "walkthrough":
        walkthrough(a.clips, a.out, a.shape)
    else:
        reel(a.kind, a.clips, a.out, a.shape)


if __name__ == "__main__":
    main()
