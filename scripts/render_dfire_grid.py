"""A grid of D-Fire test images with the trained model's boxes over the dataset's labels.

Rows: images labeled with fire and smoke, smoke only, fire only, and nothing. Each row is a
random draw (fixed seed) from D-Fire's test split, not picked by hand. Only AoF files are drawn:
they come from the D-Fire authors' own cameras. WEB files were collected from the web and
PublicDataset files keep their providers' terms, so neither is shown. The model is the trained
PyTorch checkpoint run on the computer (float, not the board's w8a8), boxes at 0.35 or more,
the rule's level, drawn with the studio brand's overlay (v4): smoke azure, fire pink. Thin gray
outlines are D-Fire's labels.

    .venv/bin/python scripts/render_dfire_grid.py runs/s640/best.pth -o images/dfire-grid.jpg
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vendor" / "YOLOX"))
import brand_tokens as T  # noqa: E402
import fine as F  # noqa: E402  (the studio brand, on the path through brand_tokens)
import typo  # noqa: E402
from dfire_exp import DFireExp  # noqa: E402
from yolox.data.data_augment import ValTransform  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

NAMES = {0: "Smoke", 1: "Fire"}
ROWS = [("Fire and smoke", {0, 1}), ("Smoke", {0}), ("Fire", {1}), ("Nothing labeled", set())]
TW, TH, G, M, LW = 480, 300, 16, 48, 330
LEVEL = 0.35
SEED = 4                                   # the project's ground seed (media/brand.json)
COLOUR = {0: F.AZURE, 1: F.PINK}           # smoke, fire: the footage set's first two classes (red is the alert's)
STROKE = 0.75                              # fine.Overlay's scale on a 480 px tile: 18 px labels, 3.75 px boxes
LABELS = 4


def labels(path):
    out = []
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                out.append((int(p[0]), *map(float, p[1:])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default=os.path.expanduser("~/Datasets/d-fire/dfire_yolo/test"))
    ap.add_argument("--per-row", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    exp = DFireExp(**ck["exp_args"])
    model = exp.get_model()
    model.load_state_dict(ck["model"])
    model.eval()
    tf = ValTransform(legacy=False)
    data = Path(a.data)
    imgs = sorted(p for p in (data / "images").iterdir() if p.name.startswith("AoF"))
    groups = {}
    for p in imgs:
        cls = frozenset(c for c, *_ in labels(data / "labels" / (p.stem + ".txt")))
        groups.setdefault(cls, []).append(p)
    rng = random.Random(a.seed)
    W = LW + a.per_row * (TW + G) + M - G
    H = M + len(ROWS) * (TH + G) - G + 130
    sheet = T.ground((W, H), "low", seed=SEED)
    d = ImageDraw.Draw(sheet)
    for r, (title, want) in enumerate(ROWS):
        pick = rng.sample(groups[frozenset(want)], a.per_row)
        y = M + r * (TH + G)
        typo.put(d, (M, y + 40), title, "Bold", 28, fill=T.TEXT)
        typo.put(d, (M, y + 76), f"{len(groups[frozenset(want)]):,} camera images", "SemiBold", 20, fill=T.TEXT_2)
        for k, p in enumerate(pick):
            bgr = cv2.imread(str(p))
            h, w = bgr.shape[:2]
            x_, _ = tf(bgr, None, exp.test_size)
            with torch.no_grad():
                o = postprocess(model(torch.from_numpy(x_).unsqueeze(0).float()), exp.num_classes,
                                0.01, exp.nmsthre)[0]
            s = min(TW / w, TH / h)
            tw, th = int(w * s), int(h * s)
            tile = Image.new("RGB", (TW, TH), T.INK)
            ox, oy = (TW - tw) // 2, (TH - th) // 2
            tile.paste(Image.fromarray(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)[:, :, ::-1]), (ox, oy))
            ov = F.Overlay(tile, s=STROKE, window=(ox, oy, ox + tw, oy + th))   # drawn on the photo only: no label on the tile's ground
            for c, cx, cy, bw, bh in labels(data / "labels" / (p.stem + ".txt")):    # D-Fire's labels: bone hairlines
                x1, y1, x2, y2 = ox + (cx - bw / 2) * tw, oy + (cy - bh / 2) * th, ox + (cx + bw / 2) * tw, oy + (cy + bh / 2) * th
                ov.path([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], T.TEXT_2, F.HAIR, ka=0.35)
            n = 0
            if o is not None:
                rr = min(exp.test_size[0] / h, exp.test_size[1] / w)
                for x1, y1, x2, y2, s1, s2, c in sorted(o.tolist(), key=lambda q: -q[4] * q[5]):
                    sc = s1 * s2
                    if sc < LEVEL:
                        continue
                    b = [v / rr * s for v in (x1, y1, x2, y2)]
                    box = (ox + b[0], oy + b[1], b[2] - b[0], b[3] - b[1])
                    ov.box(box, COLOUR[int(c)])
                    if n < LABELS:
                        off = F.BOX / 2 * ov.s
                        text = f"{NAMES[int(c)]} {sc:.2f}"
                        lh = ov._size(ov._parts(text), round(F.LABEL * ov.s), None)[1]
                        if box[1] - off - lh < oy and box[1] + box[3] + off + lh <= oy + th:
                            # no room above a box at the photo's top: fine.Overlay would put the label inside
                            # its top edge and hide a small box, so it goes under the box instead
                            ov.chip(box[0] - off, box[1] + box[3] + off, text, under=True)
                        else:
                            ov.chip(box[0] - off, box[1] - off, text, box=box)
                    n += 1
            tile.paste(ov.render(), (ox, oy))
            x = LW + k * (TW + G)
            sheet.paste(tile, (x, y))
            d.rectangle((x - 1, y - 1, x + TW, y + TH), outline=T.LINE, width=1)
            print(p.name, "boxes", n)
    typo.put(d, (M, H - 76), "Test images from D-Fire's own cameras (AoF files), drawn at random (seed 7).",
             "SemiBold", 20, fill=T.TEXT_2)
    typo.put(d, (M, H - 44), "Boxes: the trained model, score 0.35 or more (pink fire, azure smoke). "
             "Thin gray outlines: D-Fire's labels.", "SemiBold", 20, fill=T.TEXT_2)
    T.mark_at(sheet, W - M, H - 40)
    sheet.save(a.out, quality=88)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
