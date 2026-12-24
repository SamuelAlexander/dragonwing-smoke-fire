"""The app's overlay for the guide's media, in Sam's brand (v4), drawn with the studio
brand's fine.Overlay on a clean source frame from the board's own log.

The board app draws its live overlay with hud.py (qtivcomposer, BGRA); the stills, reels,
hero and covers re-draw the same logged scene here, so every box, state and timer is the
app's own for that frame:

  a detection the rule ignores   bone corner ticks (under the level or outside every zone)
  a box that counts, timer on    amber box; the headline "Fire seen" with the seconds in amber
  the alert                      red boxes; one solid red chip "Fire alert | Whole view"
  nothing counting               the headline "All clear" in green
  a watched zone                 the aqua band (only zones smaller than the whole view)

The title ("Smoke and fire watch") and the camera clock sit as small fixed plates top left
and top right, as on the app's overlay. Nothing here counts or times anything.

    import overlay
    img = overlay.draw(frame_rgb, scene(rec, cfg), clock="00:00:04")    # Pillow RGB in and out
"""
from __future__ import annotations

import os
import sys

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import fine as F  # noqa: E402
import tokens as TK  # noqa: E402

TITLE = "Smoke and fire watch"
CAMERA = "CAM 01"
LABELS = 4                      # box labels per frame, highest score first: more turn into clutter
NAME = {"fire": "Fire", "smoke": "Smoke"}
FULL = [(0, 0), (1, 0), (1, 1), (0, 1)]


def status(sc):
    """The frame's headline parts and whether it is the alert chip: the app's own wording."""
    zones = sc["zones"]
    alert = [z for z in zones if z["state"] == "alert"]
    counting = [z for z in zones if z["state"] == "counting"]
    if alert:
        z = alert[0]
        return [(f"{NAME.get(z['cause'], 'Fire')} alert", "Bold", F.INK), F.DIV, (z["name"], "Bold", F.INK)], F.ALERT
    if counting:
        z = max(counting, key=lambda q: q["progress"])
        return [(f"{NAME.get(z['cause'], 'Fire')} seen", "SemiBold", TK.TEXT), (f"{z['secs']:.1f} s", "Bold", F.WARN)], None
    return [("All clear", "SemiBold", F.OK)], None


def inset(b, off, lo, hi):
    """A box flush with the frame's side, moved in by its half stroke for label placement
    only: fine.Overlay tries a label under its box only when it fits inside the frame, and
    a box at x = 0 puts that spot 2 px outside, so the label fell back onto the title plate."""
    x1, x2 = max(b[0], lo + off + 1), min(b[0] + b[2], hi - off - 1)
    return b if (x1, x2) == (b[0], b[0] + b[2]) else (x1, b[1], x2 - x1, b[3])


def shown(b, x1, y1, x2, y2):
    """The share of box b (xywh) inside the rectangle x1, y1, x2, y2: a box that a crop has
    mostly cut off keeps no label (it would sit pinned to the edge with no box beside it)."""
    w = max(0.0, min(b[0] + b[2], x2) - max(b[0], x1))
    h = max(0.0, min(b[1] + b[3], y2) - max(b[1], y1))
    return w * h / max(1e-9, b[2] * b[3])


def draw(frame, sc, clock=None, s=None, window=None, osd=True, labels=LABELS, head=F.HEAD, clear=None, avoid=None, tags=True,
         label_max=1.0):
    """frame: the clean source frame (Pillow RGB, any size); sc: the scene of one logged
    frame (render_stills.scene: boxes and zone polygons normalized to the frame). window:
    draw for that crop of the frame (x1, y1, x2, y2 in frame px). osd=False draws the
    objects only (a small crop); tags=False leaves out the title and clock plates (covers);
    label_max: boxes wider than this share of the frame keep no label (a cover's crop cuts them).
    Returns the overlaid image (the window's size)."""
    W, H = frame.size
    o = F.Overlay(frame, s, window)
    if clear is not None:
        o.keep_clear(clear)
    if avoid is not None:
        o.avoid(avoid)
    px = lambda b: (b[0] * W, b[1] * H, b[2] * W, b[3] * H)          # noqa: E731
    for z in sc["zones"]:
        if not z.get("full_frame") and [tuple(p) for p in z["poly"]] != FULL:
            o.zone([(x * W, y * H) for x, y in z["poly"]])
    off = F.BOX / 2 * o.s
    counted = sorted((d for d in sc["dets"] if d["counted"]), key=lambda d: -d["score"])
    for d in sc["dets"]:
        if not d["counted"]:
            o.ticks(px(d["box"]))
    k = 0
    for d in counted:
        b = px(d["box"])
        o.box(b, F.ALERT if d.get("zone_state") == "alert" else F.WARN)
        fills = d["box"][2] >= 0.9 and d["box"][1] <= 0.08 and d["box"][1] + d["box"][3] >= 0.92
        # a box that fills the frame has no free spot for its label (the plates sit in its top
        # corners), and one the crop has mostly cut off has no box beside it: neither gets one
        if k < labels and d["box"][2] <= label_max and not fills and shown(b, *(window or (0, 0, W, H))) >= 0.5:
            k += 1
            o.chip(b[0] - off, b[1] - off, f"{NAME[d['label']]} {d['score']:.2f}", box=inset(b, off, *((window[0], window[2]) if window else (0, W))))
    if osd:
        x0, y0 = (window[0], window[1]) if window else (0, 0)
        x1 = window[2] if window else W
        e = F.EDGE * o.s
        if tags:
            o.chip(x0 + e, y0 + e, [(TITLE, "SemiBold", TK.TEXT_2)], size=18, fixed=True, under=True)
        if tags and clock:
            o.chip(x1, y0 + e, [(f"{CAMERA}  {clock}", "SemiBold", TK.TEXT_2)], size=18, fixed=True, under=True)
        parts, solid = status(sc)
        o.chip(x0 + e, y0 + e + (46 * o.s if tags else 0), parts, solid=solid, size=head, fixed=True, under=True)
    return o.render()


BUSY = 20       # luma std dev (0-255) of a corner too busy for the bare bug: it gets an ink plate


def busy(img, corner="br", lift=0.0):
    """Luma std dev (0-255) under the corner bug: above BUSY, texture hides a 35 % mark."""
    from PIL import ImageStat
    return ImageStat.Stat(img.convert("L").crop(TK.bug_box(*img.size, corner=corner, lift=lift))).stddev[0]


def plate_bug(img, corner="br", lift=0.0):
    """The bug in white on a small ink plate, like the overlay's labels: for a busy corner."""
    from PIL import ImageDraw
    x1, y1, x2, y2 = TK.bug_box(*img.size, corner=corner, lift=lift)
    p = round(0.3 * (y2 - y1))
    ImageDraw.Draw(img).rectangle((x1 - p, y1 - p, x2 + p, y2 + p), fill=TK.INK)
    return TK.paste_bug(img, corner=corner, lift=lift, colour="white")


def bug(img, dets=(), lift=0.0):
    """The corner bug on a bare overlaid frame: bottom right, or bottom left when a counted
    box covers the bottom-right corner or the left one is calmer. When both are busy, the
    bug sits on a small ink plate (plate_bug)."""
    W, H = img.size

    def cost(corner):
        x1, y1, x2, y2 = TK.bug_box(W, H, corner=corner, lift=lift)
        hit = any(d["box"][0] * W < x2 and x1 < (d["box"][0] + d["box"][2]) * W and d["box"][1] * H < y2
                  and y1 < (d["box"][1] + d["box"][3]) * H for d in dets if d.get("counted"))
        return (hit, busy(img, corner, lift) - (8 if corner == "br" else 0))
    corner = min(("br", "bl"), key=cost)
    if cost(corner)[1] > BUSY:
        return plate_bug(img, corner, lift)
    return TK.paste_bug(img, corner=corner, lift=lift)
