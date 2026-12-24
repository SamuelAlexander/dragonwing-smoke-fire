"""Cover photos for media/brand.json (brand v4), from the board's own logs: a stock clip's frame
at the moment render_stills.py picks under the shipped rule (the alert, or the best-scored
frame when the rule stayed quiet), cropped to the cover's photo window round the boxes that
count, with the app's overlay drawn for that crop (overlay.py: boxes, state and timer are the
app's for that frame). ~/Projects/studio/brand/tools/render.py calls these as photo functions:

    "photo": "scripts/brand_photos.py:forest"      the forest fire at night (clip 7533265)
    "photo": "scripts/brand_photos.py:house"       the burning house (clip 5622766)
    "photo": "scripts/brand_photos.py:light"       the flashing traffic light (clip 4208220)
    "photo": "scripts/brand_photos.py:steam"       the steam vent (clip 41024231)

Thumbnails keep YouTube's duration corner (fine.BADGE) free of the headline, and the crop keeps
the boxes and their labels out of it without leaving a box as a sliver at its side. Needs the
stock clips (CLIPS, default ~/Datasets/smoke-fire-stock/h264: restore it from the vault).
"""
from __future__ import annotations

import json
import os
import sys

from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import overlay  # noqa: E402
from overlay import F  # noqa: E402

CLIPS = os.environ.get("CLIPS", os.path.expanduser("~/Datasets/smoke-fire-stock/h264"))
RUNS = os.path.join(ROOT, "results", "eval", "runs")
SHIPPED = ["fire_alone_s=8", "smoke_alone_s=10"]
HEAD = 26                     # the headline before the cover's stroke scale (h / 480): 39 px on a thumbnail


def moment(cid):
    """(clean frame, the app's scene, clock) at the still's moment, under the shipped rule."""
    import cv2
    from render_stills import pick, scene
    import hud
    run = os.path.join(RUNS, cid)
    _, i, frames, _ = pick(run, SHIPPED)
    cfg = json.load(open(os.path.join(run, "run.json")))["rule"]
    cap = cv2.VideoCapture(os.path.join(CLIPS, f"{cid}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    assert ok, f"clip {cid} unreadable: restore ~/Datasets/smoke-fire-stock"
    return Image.fromarray(frame[:, :, ::-1]), scene(frames[i], cfg), hud.clock_text(frames[i]["t"])


def cover(cid):
    def fn(w, h):
        frame, sc, clock = moment(cid)
        k = max(w / frame.width, h / frame.height)
        big = frame.resize((round(frame.width * k), round(frame.height * k)), Image.LANCZOS)
        if k > 1:
            big = big.filter(ImageFilter.UnsharpMask(1.2 * k, 50, 2))
        px = lambda b: (b[0] * big.width, b[1] * big.height, b[2] * big.width, b[3] * big.height)    # noqa: E731
        counted = [d for d in sc["dets"] if d["counted"]]
        small = [px(d["box"]) for d in counted if d["box"][2] < 0.5]       # a box the crop can keep whole
        bw, bh = F.BADGE[0] * 1280, F.BADGE[1] * 720
        lab = F.LABEL * h / 480                                          # a label's font size on this cover
        must = small[:3]

        def clear_of_badge(win, b):     # the box and the label over it stay out of the duration badge,
            x1, y1, x2, y2 = b[0], b[1] - 2 * lab, max(b[0] + b[2], b[0] + 6 * lab), b[1] + b[3]
            sliver = any(m[0] < win[2] and m[0] + m[2] > win[0] and not (m[0] >= win[0] and m[0] + m[2] <= win[2])
                         for m in must)  # and no small box is left as a sliver at the crop's side
            return not sliver and (x2 <= win[2] - bw or y2 <= win[3] - bh or x1 >= win[2] or y1 >= win[3])
        win = F.best_window(big.size, w / h, must=must, want=[px(d["box"]) for d in counted],
                            pad=round(0.03 * w), strict=False, ok=clear_of_badge)
        clear = (win[2] - bw, win[3] - bh, bw, bh)
        return overlay.draw(big, sc, clock, s=h / 480, window=win, tags=False, head=HEAD, labels=3, clear=clear,
                            label_max=0.5)
    return fn


forest = cover("7533265")
house = cover("5622766")
light = cover("4208220")
steam = cover("41024231")


if __name__ == "__main__":                       # a quick look: python3 scripts/brand_photos.py forest 700 720
    name, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    globals()[name](w, h).save(f"/tmp/{name}.png")
    print(f"/tmp/{name}.png")
