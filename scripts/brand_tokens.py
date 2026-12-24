"""Sam's brand tokens for this repo's renderers: the studio brand (v4, petrol and copper,
since 14 Dec 2026), re-exported with two helpers the renderers share.

    import brand_tokens as T
    img = T.ground((1080, 1920), "tall")         # a brand ground (grounds.py), never over footage
    T.mark_at(img, right, bottom)                 # the mark on a brand ground, at a layout's spot
    T.paste_bug(img)                              # the corner bug on bare footage

Colors, fonts, grounds and the mark come from ~/Projects/studio/brand (STUDIO overrides);
Montserrat also ships in assets/fonts (SIL OFL 1.1). The rules: the studio's brand skill.
"""
import os
import sys

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
from tokens import *  # noqa: E402,F401,F403
from tokens import MARK, MARK_SMALL, paste_mark  # noqa: E402,F401

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf")
        for w in ("Regular", "Medium", "SemiBold", "Bold", "ExtraBold")}


def mark_at(img, right, bottom, frame=None, frac=MARK):
    """The mark on a brand ground (bone at 85 %), its bottom-right corner at (right, bottom),
    sized to frac of the short side of the whole frame (frame=(W, H) when img is a part)."""
    W, H = frame or img.size
    return paste_mark(img, right, bottom, "r", h=frac * min(W, H))
