#!/usr/bin/env python3
"""A README GIF from a rendered clip, with the brand's state colors kept in its palette.

A palette built from the clip alone lets the few pixels in the state colors lose out to the
footage (a running timer's amber turns beige). So the palette is ffmpeg's palettegen for the
clip, a few colors short, plus the brand v4 colors that carry meaning on these frames
(RESERVED: the states, azure and pink boxes, the copper accent) put in by hand; paletteuse
maps every pixel to the nearest entry. The method is the luggage guide's hero_gif.py.

    python3 scripts/make_gif.py images/hero.mp4 images/hero.gif --t 6 --fps 8 --width 600
    python3 scripts/make_gif.py media/reel-catches-4x3.mp4 images/catches.gif --t 18 --fps 6 --width 560 --check

Needs ffmpeg (FFMPEG from the environment, as under offload), numpy and Pillow. 4 threads.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
LIMIT = 10_000_000                   # common upload limits (Hackster, X) start at 10 MB

# brand v4 tokens (~/Projects/studio/brand/tokens.py, fine.py)
RESERVED = {
    "warn": (0xFA, 0xCA, 0x34),
    "alert": (0xF0, 0x34, 0x3A),
    "alert fill": (0xB2, 0x18, 0x20),
    "ok": (0x4E, 0xD6, 0x8C),
    "azure": (0x1E, 0x9E, 0xFF),
    "pink": (0xFF, 0x7A, 0xC8),
    "copper": (0xEC, 0x8A, 0x46),
    "ink": (0x0D, 0x17, 0x15),
    "bone": (0xF2, 0xF4, 0xEE),
}


def ff(*args):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-threads", "4", *args], check=True)


def build(src, out, t, fps, width, colours, dither):
    chain = f"fps={fps},scale={width}:-2:flags=lanczos"
    with tempfile.TemporaryDirectory() as tmp:
        raw, pal = os.path.join(tmp, "raw.png"), os.path.join(tmp, "pal.png")
        n = colours - len(RESERVED)
        ff("-t", str(t), "-i", src, "-vf", f"{chain},palettegen=max_colors={n}:reserve_transparent=0:stats_mode=diff", raw)
        cols = [tuple(c) for c in np.asarray(Image.open(raw).convert("RGB")).reshape(-1, 3)[:n]]
        cols += list(RESERVED.values())
        Image.fromarray(np.array(cols + [cols[0]] * (256 - len(cols)), np.uint8).reshape(16, 16, 3)).save(pal)
        ff("-t", str(t), "-i", src, "-i", pal, "-lavfi",
           f"[0:v]{chain}[x];[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle", "-loop", "0", out)
    size = os.path.getsize(out)
    print(f"{out}: {size:,} bytes")
    return size


def check(path, fps):
    """Pixels within 12 of each state color, per frame: the frame with the most of each."""
    gif = Image.open(path)
    keys = ("warn", "alert", "ok")
    best = {k: (0, 0) for k in keys}
    for i in range(gif.n_frames):
        gif.seek(i)
        a = np.asarray(gif.convert("RGB")).astype(int)
        for k in keys:
            m = int((np.abs(a - np.array(RESERVED[k])).max(axis=2) <= 12).sum())
            if m > best[k][0]:
                best[k] = (m, i)
    for k, (m, i) in best.items():
        print(f"  {k:6s} {m:7,d} px at most (frame {i}, {i / fps:.1f} s)")
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--t", type=float, required=True, help="seconds from the start")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--width", type=int, default=600)
    ap.add_argument("--colours", type=int, default=128)
    ap.add_argument("--dither", default="bayer:bayer_scale=5")
    ap.add_argument("--check", action="store_true", help="count the state colours' pixels per frame")
    a = ap.parse_args()
    size = build(a.src, a.out, a.t, a.fps, a.width, a.colours, a.dither)
    if a.check:
        check(a.out, a.fps)
    if size >= LIMIT:
        sys.exit(f"{a.out} is {size:,} bytes, over {LIMIT:,}")
