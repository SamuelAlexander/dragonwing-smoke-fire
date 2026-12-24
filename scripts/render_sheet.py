"""A grid of stills with a two-line caption under each, for the README's failure figure.

Each --tile is "image|title|line|state[|x1,y1,x2,y2]": the optional box (fractions of
the image) is blurred, for a number plate or a face. The title's words after its colon are the
state the rule ended on, in its color (brand round 5): alert red, with a 3 px red frame round the
photo; quiet green; missed amber (its timer still running). Brand v4: the low ground, other
photos in a hairline, one mark. The stills come from render_stills.py.

    .venv/bin/python scripts/render_sheet.py --cols 3 -o images/false-alerts.png \\
        --tile "images/stills/false-alert_steam_41024231.jpg|Steam vent|Smoke alone: alert at 10.0 s, was 5.0 s|alert" ...
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402

TW, TH, CAP, G, M = 640, 360, 92, 24, 48       # tile, caption, gap, outer margin
SEED = 4                                        # the project's ground seed (media/brand.json)
STATE = {"alert": T.ALERT, "quiet": T.OK, "missed": T.WARN}


def main():
    import typo
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", action="append", required=True)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    rows = (len(a.tile) + a.cols - 1) // a.cols
    W, H = 2 * M + a.cols * TW + (a.cols - 1) * G, 2 * M + rows * (TH + CAP) + (rows - 1) * G
    sheet = T.ground((W, H), "low", seed=SEED)
    d = ImageDraw.Draw(sheet)
    for k, spec in enumerate(a.tile):
        path, title, line, state, *blur = spec.split("|")
        x, y = M + (k % a.cols) * (TW + G), M + (k // a.cols) * (TH + CAP + G)
        img = Image.open(path).convert("RGB").resize((TW, TH), Image.LANCZOS)
        if blur:
            b = [float(v) for v in blur[0].split(",")]
            r = (int(b[0] * TW), int(b[1] * TH), int(b[2] * TW), int(b[3] * TH))
            img.paste(img.crop(r).filter(ImageFilter.GaussianBlur(12)), r[:2])
        sheet.paste(img, (x, y))
        if state == "alert":                                                      # an alert: a 3 px red frame
            d.rectangle((x, y, x + TW - 1, y + TH - 1), outline=T.ALERT, width=3)
        else:                                                                     # otherwise a 1 px hairline
            d.rectangle((x - 1, y - 1, x + TW, y + TH), outline=T.LINE, width=1)
        k0 = title.index(": ") + 2 if ": " in title else 0                        # the state's words in its color
        typo.put(d, (x, y + TH + 26), title, "Bold", 26, fill=T.TEXT, spans=[(k0, len(title), STATE[state])])
        typo.put(d, (x, y + TH + 62), line, "SemiBold", 20, fill=T.TEXT_2)
    T.mark_at(sheet, W - M, H - M + 14)
    sheet.save(a.out, optimize=True)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
