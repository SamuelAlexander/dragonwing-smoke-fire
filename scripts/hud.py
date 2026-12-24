"""Overlay for the smoke and fire watch: a transparent BGRA layer, composited on the GPU.

Adapted from the unattended-luggage guide's overlay (same look, same helpers):
dark square panels, Montserrat, every antialiased stroke over a dark outline.
Colors carry state only: blue = detected, counted, zone clear; amber = a zone is
counting towards an alert; red = alert. Gray thin boxes are detections the rule
ignores (under the score level, or outside every watched zone).

    hud = Hud(1920, 1080)
    layer = hud.render(scene, clock="00:00:12")
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts")
FONTS = {"bold": "Montserrat-Bold.ttf", "semi": "Montserrat-SemiBold.ttf"}

# Palette, RGB (dark theme)
WHITE = (255, 255, 255)
INK = (12, 13, 15)            # outlines
PANEL = (20, 22, 26)          # panels and labels
LINE = (48, 52, 60)           # dividers
TEXT = (242, 243, 245)        # primary text
GREY = (150, 156, 166)        # secondary text
BLUE = (50, 83, 220)          # #3253DC Qualcomm blue: owner and bag tags
BLUE_LINE = (110, 140, 255)   # the same, as strokes on video
AMBER = (255, 178, 36)        # owner away
RED = (240, 52, 58)           # alert: strokes, borders, text on dark
RED_FILL = (178, 24, 32)      # alert behind white text (white on it: about 7:1 contrast)
GREEN = (52, 211, 132)        # all clear
AMBER_TEXT, GREEN_TEXT = AMBER, GREEN   # older names, same colors on dark


def _bgra(rgb, a: float = 1.0) -> tuple:
    """Straight-alpha BGRA color (what qtivcomposer blends)."""
    r, g, b = rgb
    return (b, g, r, 255 * a)


def _mss(secs: float) -> str:
    s = max(0, int(secs))
    return f"{s // 60}:{s % 60:02d}"


class _Text:
    """TrueType text: OpenCV's FreeType module (in the QIM SDK container), or Pillow
    where OpenCV was built without it (handy for rendering stills on a laptop)."""

    def __init__(self, path: str):
        self.ft = None
        if hasattr(cv2, "freetype"):
            self.ft = cv2.freetype.createFreeType2()
            self.ft.loadFontData(path, 0)
        else:
            from PIL import ImageFont
            self.path, self.ImageFont, self.cache = path, ImageFont, {}

    def _pil(self, size):
        if size not in self.cache:
            self.cache[size] = self.ImageFont.truetype(self.path, size)
        return self.cache[size]

    def width(self, text: str, size: int) -> int:
        if self.ft:
            return self.ft.getTextSize(text, size, -1)[0][0]
        return int(self._pil(size).getlength(text))

    def cap(self, size: int) -> int:
        if self.ft:
            return self.ft.getTextSize("H", size, -1)[0][1]
        b = self._pil(size).getbbox("H")
        return b[3] - b[1]

    def put(self, img, text, x, base, size, rgb):
        """Draw onto an opaque area of the BGRA layer, baseline at `base`."""
        if self.ft:
            self.ft.putText(img, text, (int(x), int(base)), size, _bgra(rgb), -1,
                            cv2.LINE_AA, True)
            return
        from PIL import Image, ImageDraw
        font = self._pil(size)
        l, t, r, b = font.getbbox(text, anchor="ls")
        x0, y0 = int(x) + l, int(base) + t
        w, h = r - l, b - t
        H, W = img.shape[:2]
        if w <= 0 or h <= 0 or x0 >= W or y0 >= H:
            return
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).text((-l, -t), text, font=font, fill=255, anchor="ls")
        m = np.asarray(mask, np.float32)[:, :, None] / 255.0
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(W, x0 + w), min(H, y0 + h)
        m = m[ya - y0:yb - y0, xa - x0:xb - x0]
        roi = img[ya:yb, xa:xb, :3].astype(np.float32)
        col = np.array(_bgra(rgb)[:3], np.float32)
        img[ya:yb, xa:xb, :3] = (roi * (1 - m) + col * m).astype(np.uint8)


class Hud:
    def __init__(self, width: int, height: int, font_dir: str = FONT_DIR, camera: str = "CAM 01",
                 osd: bool = True):
        self.w, self.h = width, height
        self.camera = camera
        self.osd = osd                             # False: objects only (multi-camera tiles)
        self.u = max(height, 720) / 1080           # 1 unit = 1 px at 1080p
        self.buf = np.zeros((height, width, 4), np.uint8)
        self._dirty: list[tuple[int, int, int, int]] = []
        self._prev: list[tuple[int, int, int, int]] = []
        self.text = {k: _Text(os.path.join(font_dir, v)) for k, v in FONTS.items()}

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    # ----------------------------------------------------------------- dirty rects
    def mark(self, x1, y1, x2, y2, pad=6):
        """Remember a drawn region: only these are cleared next frame."""
        p = self.px(pad)
        x1, y1 = max(0, int(min(x1, x2)) - p), max(0, int(min(y1, y2)) - p)
        x2, y2 = min(self.w, int(max(x1, x2)) + p + 1), min(self.h, int(max(y1, y2)) + p + 1)
        if x2 > x1 and y2 > y1:
            self._dirty.append((x1, y1, x2, y2))

    # ----------------------------------------------------------------- objects
    def box(self, img, x1, y1, x2, y2, rgb, t, a=1.0):
        """Rounded box: a dark outline, then the colored stroke on top of it."""
        r = max(self.px(6), min(self.px(14), (x2 - x1) // 6, (y2 - y1) // 6))
        self.mark(x1, y1, x2, y2, t + 6)
        self._rrect(img, x1, y1, x2, y2, r, _bgra(INK, 0.55 * a), t + 2 * self.px(1.5))
        self._rrect(img, x1, y1, x2, y2, r, _bgra(rgb, a), t)

    @staticmethod
    def _rrect(img, x1, y1, x2, y2, r, color, t):
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
        for (cx, cy), ang in (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270),
                              ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90)):
            cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, t, cv2.LINE_AA)

    def label_rect(self, x, y_bottom, text):
        """Where label() would draw: (x1, y1, x2, y2), after the same clamping."""
        size = max(15, self.px(24))
        padx, pady = self.px(11), self.px(9)
        w = padx + self.text["semi"].width(text, size) + padx
        h = self.text["semi"].cap(size) + 2 * pady
        x1 = int(min(max(0, x), self.w - w - 1))
        y2 = int(min(max(h, y_bottom), self.h - 1))
        return x1, y2 - h, x1 + w, y2

    def osd_rects(self, scene, clock):
        """Screen areas the on-screen display uses: box labels keep out of them."""
        if not self.osd:
            return []
        ts, ss, cs = max(17, self.px(26)), max(15, self.px(22)), max(15, self.px(22))
        tb, ts_ = self.text["bold"], self.text["semi"]
        padx, pady, gap = self.px(16), self.px(14), self.px(10)
        widest = max(tb.width("Smoke and fire watch", ts), ts_.width("Smoke alert  ·  " + max(
            (z["name"] for z in scene["zones"]), key=len, default=""), ss), self.px(300))
        w = self.px(6) + padx + widest + padx
        h = pady + tb.cap(ts) + gap + ts_.cap(ss) + gap + self.px(6) + pady
        x0 = y0 = self.px(36)
        cam = self.camera + (f"   {clock}" if clock else "")
        w2 = padx + ts_.width(cam, cs) + padx
        h2 = ts_.cap(cs) + 2 * self.px(12)
        inset, L = self.px(16), self.px(36)
        corners = [(0, 0, inset + L, inset + L), (self.w - inset - L, 0, self.w, inset + L),
                   (0, self.h - inset - L, inset + L, self.h), (self.w - inset - L, self.h - inset - L, self.w, self.h)]
        return [(x0, y0, x0 + w, y0 + h), (self.w - self.px(36) - w2, y0, self.w - self.px(36), y0 + h2)] + corners

    def place_label(self, box, text, taken, bold):
        """First free spot for a box's label: above the box, then inside its top edge,
        then further down inside it. None if every spot overlaps something taken."""
        x1, y1, x2, y2 = box
        h = self.label_rect(0, 1000, text)[3] - self.label_rect(0, 1000, text)[1]
        spots = [(x1 - bold, y1 - bold), (x1 + bold, y1 + bold + h)]
        spots += [(x1 + bold, y1 + bold + h * (k + 1)) for k in range(1, 4) if y1 + bold + h * (k + 1) < y2]
        for x, yb in spots:
            r = self.label_rect(x, yb, text)
            if not any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in taken):
                return x, yb, r
        return None

    def label(self, img, x, y_bottom, text, fg, bg, bar=None, bar_rgb=None, bg_a=0.92):
        """Square label whose bottom-left corner sits at (x, y_bottom). `bar` (0..1)
        draws that share of a progress bar along its bottom edge: the countdown."""
        size = max(15, self.px(24))
        padx, pady = self.px(11), self.px(9)
        ch = self.text["semi"].cap(size)
        w = padx + self.text["semi"].width(text, size) + padx
        bh = self.px(5) if bar is not None else 0
        h = ch + 2 * pady + bh
        x1 = int(min(max(0, x), self.w - w - 1))
        y2 = int(min(max(h, y_bottom), self.h - 1))
        y1, x2 = y2 - h, x1 + w
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(bg, bg_a), -1)
        if bar is not None:
            cv2.rectangle(img, (x1, y2 - bh), (x2, y2), _bgra(LINE), -1)
            if bar > 0:
                cv2.rectangle(img, (x1, y2 - bh), (x1 + int(w * min(1.0, bar)), y2), _bgra(bar_rgb), -1)
        self.text["semi"].put(img, text, x1 + padx, y1 + pady + ch, size, fg)
        return x1, y1, x2, y2

    def line(self, img, p, q, rgb, t):
        self.mark(min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]), t + 6)
        cv2.line(img, p, q, _bgra(INK, 0.55), t + 2 * self.px(1.5), cv2.LINE_AA)
        cv2.line(img, p, q, _bgra(rgb), t, cv2.LINE_AA)

    def _xyxy(self, b):
        return (int(b.x * self.w), int(b.y * self.h),
                int((b.x + b.w) * self.w), int((b.y + b.h) * self.h))

    # ----------------------------------------------------------------- scene
    def render(self, scene: dict, clock: str | None = None, hints=None) -> np.ndarray:
        """scene: {"t", "dets": [{label, score, box, counted, zone_state}],
        "zones": [{name, poly, state: clear|counting|alert, progress, cause, secs}]}"""
        img = self.buf
        for x1, y1, x2, y2 in self._prev:              # clear last frame's drawing
            img[y1:y2, x1:x2] = 0
        self._dirty = []
        t = scene.get("t", 0.0)
        pulse = 0.5 + 0.5 * math.cos(t * 2 * math.pi)  # 1 Hz, 0..1
        stroke, bold = self.px(3), self.px(5)
        colour = {"clear": BLUE_LINE, "counting": AMBER, "alert": RED}

        for z in scene["zones"]:                       # watched zones, under the boxes
            if z.get("full_frame"):
                continue
            pts = np.array([[int(x * self.w), int(y * self.h)] for x, y in z["poly"]], np.int32)
            xs, ys = pts[:, 0], pts[:, 1]
            self.mark(xs.min(), ys.min(), xs.max(), ys.max(), stroke + 6)
            rgb = colour[z["state"]] if z["state"] != "clear" else GREY
            cv2.polylines(img, [pts], True, _bgra(INK, 0.55), stroke + 2 * self.px(1.5), cv2.LINE_AA)
            cv2.polylines(img, [pts], True, _bgra(rgb, 0.9), stroke, cv2.LINE_AA)
            self.label(img, xs.min(), ys.min() + self.px(44), z["name"], TEXT, PANEL)

        taken = self.osd_rects(scene, clock)
        labels = []
        for d in sorted(scene["dets"], key=lambda q: (not q["counted"], -q["score"])):
            x, y, w, h = d["box"]
            x1, y1, x2, y2 = int(x * self.w), int(y * self.h), int((x + w) * self.w), int((y + h) * self.h)
            if not d["counted"]:                       # seen, but under the level or outside
                self.box(img, x1, y1, x2, y2, GREY, self.px(2), 0.8)
                continue
            state = d.get("zone_state", "counting")
            rgb = colour[state]
            if state == "alert":
                o = self.px(10)
                self.box(img, x1 - o, y1 - o, x2 + o, y2 + o, RED, stroke, 0.25 + 0.75 * pulse)
            self.box(img, x1, y1, x2, y2, rgb, bold)
            name = "Fire" if d["label"] == "fire" else "Smoke"
            fg, bg = (WHITE, RED_FILL) if state == "alert" else (TEXT, PANEL)
            text = f"{name} {d['score']:.2f}"
            spot = self.place_label((x1, y1, x2, y2), text, taken, bold)
            if spot:                                   # no free spot: the box speaks alone
                taken.append(spot[2])
                labels.append((spot[0], spot[1], text, fg, bg, 1.0 if state == "alert" else 0.92))
        for x, yb, text, fg, bg, a in labels:          # labels over every outline
            self.label(img, x, yb, text, fg, bg, bg_a=a)

        if self.osd:
            self._viewfinder(img)
            self._osd(img, scene, clock)
            if hints:
                self._hints(img, hints)
        self._prev = list(self._dirty)
        return img

    def render_straight(self, scene: dict, clock: str | None = None, hints=None) -> np.ndarray:
        return self.render(scene, clock, hints)

    def _osd(self, img, scene, clock):
        """Top left: title, status by state, and a persistence bar per zone."""
        zones = scene["zones"]
        alert = [z for z in zones if z["state"] == "alert"]
        counting = [z for z in zones if z["state"] == "counting"]
        if alert:
            z = alert[0]
            edge = text_rgb = RED
            status = f"{'Fire' if z['cause'] == 'fire' else 'Smoke'} alert  ·  {z['name']}"
        elif counting:
            z = max(counting, key=lambda q: q["progress"])
            edge = text_rgb = AMBER
            status = f"{'Fire' if z['cause'] == 'fire' else 'Smoke'} seen {z['secs']:.1f} s"
        else:
            edge, text_rgb, status = GREEN, GREEN, "All clear"
        ts, ss = max(17, self.px(26)), max(15, self.px(22))
        tb, ts_ = self.text["bold"], self.text["semi"]
        padx, pady, gap = self.px(16), self.px(14), self.px(10)
        title = "Smoke and fire watch"
        bar_h = self.px(6) if counting and not alert else 0
        w = self.px(6) + padx + max(tb.width(title, ts), ts_.width(status, ss), self.px(300)) + padx
        h = pady + tb.cap(ts) + gap + ts_.cap(ss) + (gap + bar_h if bar_h else 0) + pady
        x0, y0 = self.px(36), self.px(36)
        self._panel(img, x0, y0, x0 + w, y0 + h, edge)
        xb = x0 + self.px(6) + padx
        yb = y0 + pady + tb.cap(ts)
        tb.put(img, title, xb, yb, ts, TEXT)
        yb2 = yb + gap + ts_.cap(ss)
        ts_.put(img, status, xb, yb2, ss, text_rgb)
        if bar_h:
            z = max(counting, key=lambda q: q["progress"])
            y3 = yb2 + gap
            xe = x0 + w - padx
            cv2.rectangle(img, (xb, y3), (xe, y3 + bar_h), _bgra(LINE), -1)
            cv2.rectangle(img, (xb, y3), (xb + int((xe - xb) * min(1.0, z["progress"])), y3 + bar_h),
                          _bgra(AMBER), -1)

        cs = max(15, self.px(22))                      # top right: camera and clock
        label = self.camera + (f"   {clock}" if clock else "")
        w2 = padx + ts_.width(label, cs) + padx
        h2 = ts_.cap(cs) + 2 * self.px(12)
        x2 = self.w - self.px(36) - w2
        self._panel(img, x2, y0, x2 + w2, y0 + h2)
        ts_.put(img, label, x2 + padx, y0 + self.px(12) + ts_.cap(cs), cs, TEXT)

    # ----------------------------------------------------------------- OSD (square)
    def _panel(self, img, x1, y1, x2, y2, edge_rgb=None):
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(PANEL, 0.9), -1)
        if edge_rgb is not None:
            cv2.rectangle(img, (x1, y1), (x1 + self.px(6), y2), _bgra(edge_rgb), -1)

    def _hints(self, img, hints):
        """Bottom-left key strip for the live app."""
        size = max(12, self.px(18))
        t = self.text["semi"]
        ch = t.cap(size)
        padx, gap, kp = self.px(12), self.px(18), self.px(7)
        h = ch + 2 * self.px(12)
        widths = [(t.width(k, size) + 2 * kp, t.width(d, size)) for k, d in hints]
        w = padx + sum(kw + self.px(8) + dw for kw, dw in widths) + gap * (len(hints) - 1) + padx
        x, y = self.px(36), self.h - self.px(36) - h
        self._panel(img, x, y, x + w, y + h)
        base = y + self.px(12) + ch
        x += padx
        for (k, d), (kw, dw) in zip(hints, widths):
            cv2.rectangle(img, (x, y + self.px(6)), (x + kw, y + h - self.px(6)), _bgra(TEXT), -1)
            t.put(img, k, x + kp, base, size, PANEL)
            x += kw + self.px(8)
            t.put(img, d, x, base, size, TEXT)
            x += dw + gap

    def _viewfinder(self, img):
        inset, L, t = self.px(16), self.px(36), self.px(3)
        W, H = self.w - 1, self.h - 1
        for (x, y, dx, dy) in ((inset, inset, 1, 1), (W - inset, inset, -1, 1),
                               (inset, H - inset, 1, -1), (W - inset, H - inset, -1, -1)):
            self.mark(min(x, x + dx * L), min(y, y + dy * L), max(x, x + dx * L), max(y, y + dy * L), 4)
            cv2.line(img, (x, y), (x + dx * L, y), _bgra(WHITE, 0.8), t, cv2.LINE_8)
            cv2.line(img, (x, y), (x, y + dy * L), _bgra(WHITE, 0.8), t, cv2.LINE_8)


def clock_text(t: float) -> str:
    """Video time as HH:MM:SS for the on-screen clock."""
    s = int(max(0, t))
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def blend(frame_bgr: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """CPU composite of the straight-alpha BGRA layer onto a BGR frame (stills, tests),
    the same maths qtivcomposer does on the GPU."""
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    out = frame_bgr.astype(np.float32) * (1.0 - a) + layer[:, :, :3].astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)
