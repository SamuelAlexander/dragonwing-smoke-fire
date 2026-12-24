"""The how-it-works diagram (brand v4, round 5: zones, one card per step, state colors) from
images/diagram/: how-it-works.html -> images/how-it-works.png (1600 x 1200, the README and
Hackster) and how-it-works-phone.html -> images/how-it-works-phone.png (1080 x 1350, 4:5).

    .venv/bin/python scripts/render_diagram.py assets   # the alert crop (needs the stock clips)
    .venv/bin/python scripts/render_diagram.py          # fill the numbers, grounds, shoot, mark

assets cuts a 4:3 crop round the fire box that raised the board's alert on clip 5622766
(results/eval/runs/5622766/events.jsonl), with its thin alert box drawn by the studio brand's
overlay, to images/diagram/assets/alert-fire.jpg. The pages' numbers come from results/: the
test-split mAP@0.5 (results/train/cloud/eval_test.json), the alert's timer (the same event's
duration_s) and the rule it ran under (that run's run.json: the share of frames, the window of
the alert's class, the quiet time that clears); the wait for a class seen alone is the
shipped rule's (fire_rules.Config). Needs node (arm64) and Google Chrome for brand/tools/shoot.mjs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import brand_tokens as T  # noqa: E402
import fine as F  # noqa: E402
from fire_rules import Config  # noqa: E402

D = os.path.join(ROOT, "images", "diagram")
RUN = os.path.join(ROOT, "results", "eval", "runs", "5622766")
CLIPS = os.environ.get("CLIPS", os.path.expanduser("~/Datasets/smoke-fire-stock/h264"))
SEED = 4                                   # the project's ground seed (media/brand.json)
PAGES = [("how-it-works", (1600, 1200)), ("how-it-works-phone", (1080, 1350))]


def alert_event():
    with open(os.path.join(RUN, "events.jsonl")) as f:
        return next(e for e in map(json.loads, f) if e["event"] == "alert")


def assets():
    import cv2
    e = alert_event()
    cap = cv2.VideoCapture(os.path.join(CLIPS, "5622766.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, e["frame"] - 1)          # the frame that raised it
    ok, frame = cap.read()
    assert ok, "clip 5622766 unreadable: restore ~/Datasets/smoke-fire-stock"
    img = Image.fromarray(frame[:, :, ::-1])
    W, H = img.size
    b = max((x for x in e["boxes"] if x["label"] == e["cause"]), key=lambda x: x["score"])["box"]
    box = (b[0] * W, b[1] * H, b[2] * W, b[3] * H)
    cw = max(box[2] * 2.2, box[3] * 2.2 * 4 / 3, 0.16 * W)    # the box and some of the roof round it
    ch = cw * 3 / 4
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    x0 = min(max(0, cx - cw / 2), W - cw)
    y0 = min(max(0, cy - ch / 2), H - ch)
    win = tuple(round(v) for v in (x0, y0, x0 + cw, y0 + ch))
    o = F.Overlay(img, s=(win[2] - win[0]) / 400, window=win)
    o.box(box, F.ALERT)
    out = o.render().resize((220, 164), Image.LANCZOS)
    os.makedirs(os.path.join(D, "assets"), exist_ok=True)
    out.save(os.path.join(D, "assets", "alert-fire.jpg"), quality=90)
    print("assets/alert-fire.jpg", win, e["cause"], e["duration_s"])


def main():
    if sys.argv[1:] == ["assets"]:
        return assets()
    m = json.load(open(os.path.join(ROOT, "results", "train", "cloud", "eval_test.json")))
    e = alert_event()
    rule = json.load(open(os.path.join(RUN, "run.json")))["rule"]
    fill = {"MAP50": f"{m['mAP50']:.3f}", "ALERT_S": f"{e['duration_s']:.1f} s",
            "FRAC": f"{rule['min_fraction']:.0%}", "FIRE_S": f"{rule[e['cause'] + '_s']:g} s",
            "CLEAR_S": f"{rule['clear_s']:g} s", "ALONE_S": f"{getattr(Config(), e['cause'] + '_alone_s'):g} s"}
    node = "/opt/homebrew/bin/node" if os.path.exists("/opt/homebrew/bin/node") else "node"
    for name, size in PAGES:
        T.ground(size, "low", seed=SEED).save(os.path.join(D, "assets", f"ground-low-{size[0]}x{size[1]}.png"))
        html = open(os.path.join(D, name + ".html")).read()
        for k, v in fill.items():
            html = html.replace("{{" + k + "}}", v)
        assert "{{" not in html, name
        filled = os.path.join(D, f".{name}.filled.html")
        out = os.path.join(ROOT, "images", name + ".png")
        with tempfile.TemporaryDirectory() as tmp:
            raw, shots = os.path.join(tmp, "raw.png"), os.path.join(tmp, "shots.json")
            json.dump([{"url": "file://" + filled, "out": raw, "w": size[0], "h": size[1]}], open(shots, "w"))
            open(filled, "w").write(html)
            try:
                subprocess.run([node, os.path.join(T.STUDIO, "brand", "tools", "shoot.mjs"), shots], check=True)
            finally:
                os.remove(filled)
            img = Image.open(raw).convert("RGB")
        T.mark_at(img, size[0] - 64, size[1] - 64)
        img.save(out, optimize=True)
        print(out, img.size, fill)


if __name__ == "__main__":
    main()
