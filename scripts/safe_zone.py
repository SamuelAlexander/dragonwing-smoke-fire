"""Check a 9:16 video against the Reels/Shorts safe zone: grab frames and draw the zone.

The zone (Sam's media rule): 220 px clear at the top, 440 at the bottom, 60 on the left, 140
on the right of 1080x1920. Outside it is tinted red; every caption, number, label and the
subject must sit inside the outline.

    .venv/bin/python scripts/safe_zone.py media/smoke-fire-short.mp4 3 20 40 -o media/safe-zone/short.png
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render_reel import FFMPEG  # noqa: E402

TOP, BOTTOM, LEFT, RIGHT = 220, 440, 60, 140


def grab(video, t):
    raw = subprocess.run([FFMPEG, "-v", "error", "-ss", str(t), "-i", video, "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return Image.frombuffer("RGB", (1080, 1920), raw)


def marked(img):
    w, h = img.size
    zone = (LEFT, TOP, w - RIGHT, h - BOTTOM)
    tint = Image.new("RGB", img.size, (220, 30, 30))
    mask = Image.new("L", img.size, 90)
    ImageDraw.Draw(mask).rectangle(zone, fill=0)
    out = Image.composite(tint, img, mask)
    ImageDraw.Draw(out).rectangle(zone, outline=(255, 255, 255), width=4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("times", nargs="+", type=float)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    tiles = [marked(grab(a.video, t)).resize((540, 960)) for t in a.times]
    sheet = Image.new("RGB", (len(tiles) * 550 - 10, 960), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * 550, 0))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
