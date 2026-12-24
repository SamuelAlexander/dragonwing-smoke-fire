"""Frame grabs for the README: true alerts, near misses and false alerts on bait.

For each eval run it picks one moment from the board's own log and draws the app's
overlay (overlay.py: the logged scene in brand v4) on the source frame at 1280x720:

  alert       the frame the rule raised the alert (fire or smoke clips: a true
              alert; bait clips: a false alert)
  near miss   no alert: the frame with the highest smoke or fire score, to show
              what the detector saw and why the rule stayed quiet

    .venv/bin/python scripts/render_stills.py --runs results/eval/runs \
        --clips ~/Datasets/smoke-fire-stock/h264 --out images/stills [--only 5622766 2004881]

Prints one line per still: file, clip, kind, moment, what the rule said.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hud as hudmod  # noqa: E402
import overlay  # noqa: E402
from fire_rules import overlap  # noqa: E402
from replay import load_cfg, load_frames, replay, rescore_frames  # noqa: E402

W, H = 1280, 720
# areas blurred on the source frame before the overlay (fractions x1, y1, x2, y2): a car's
# number plate in the steam clip, at the frame the shipped rule alerts on (frame 251)
BLUR = {"6527496": (0.205, 0.0, 0.32, 0.16)}


def scene(rec, cfg):
    zones = {k: [tuple(p) for p in v] for k, v in cfg["zones"].items()}
    full = [(0, 0), (1, 0), (1, 1), (0, 1)]
    zs = [dict(z, poly=zones[z["name"]], full_frame=zones[z["name"]] == full) for z in rec["zones"]]
    dets = []
    for d in rec["dets"]:
        level = cfg["fire_conf"] if d["label"] == "fire" else cfg["smoke_conf"]
        inside = [z for z in rec["zones"] if overlap(d["box"], zones[z["name"]]) >= cfg["min_overlap"]]
        counted = d["score"] >= level and bool(inside)
        zstate = max((z["state"] for z in inside), key=["clear", "counting", "alert"].index, default="clear")
        dets.append(dict(d, counted=counted, zone_state="counting" if counted and zstate == "clear" else zstate))
    return {"t": rec["t"], "dets": dets, "zones": zs}


def pick(run_dir, sets=()):
    if sets:                        # another rule: re-decide every logged frame
        frames, events = rescore_frames(run_dir, load_cfg(run_dir, sets))
    else:
        events = replay(run_dir, load_cfg(run_dir))
        frames = load_frames(run_dir)   # alert zones named by the alert's own cause
    alerts = [e for e in events if e["event"] == "alert"]
    if alerts:
        i = alerts[0]["frame"] - 1          # the frame that raised it: its boxes counted
        return "alert", i, frames, f"alert ({alerts[0]['cause']}) at {alerts[0]['t'] - frames[0]['t']:.1f} s"
    best = max(range(len(frames)), key=lambda k: max([d["score"] for d in frames[k]["dets"]], default=0))
    top = max(frames[best]["dets"], key=lambda d: d["score"], default=None)
    what = f"best {top['label']} {top['score']:.2f}, no alert" if top else "nothing detected"
    return "near-miss", best, frames, what


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/eval/runs")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", default="images/stills")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="decide under another rule, e.g. --set smoke_alone_s=0 (default: the run's own)")
    ap.add_argument("--suffix", default="", help="added to each file name, e.g. _before")
    ap.add_argument("--no-mark", action="store_true", help="leave the corner mark off (tiles for a sheet that has its own)")
    a = ap.parse_args()
    with open(os.path.join(os.path.dirname(HERE), "test-data/stock/clips.csv"), newline="") as f:
        meta = {r["id"]: r for r in csv.DictReader(f)}
    os.makedirs(a.out, exist_ok=True)
    for cid in sorted(os.listdir(a.runs)):
        run = os.path.join(a.runs, cid)
        if (a.only and cid not in a.only) or not os.path.exists(os.path.join(run, "frames.jsonl")):
            continue
        kind, i, frames, what = pick(run, a.set)
        with open(os.path.join(run, "run.json")) as f:
            cfg = json.load(f)["rule"]
        cap = cv2.VideoCapture(os.path.join(os.path.expanduser(a.clips), f"{cid}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            print(f"skip {cid}: frame {i} unreadable")
            continue
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        if cid in BLUR:
            x1, y1, x2, y2 = (int(v * n) for v, n in zip(BLUR[cid], (W, H, W, H)))
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(frame[y1:y2, x1:x2], (0, 0), 14)
        sc = scene(frames[i], cfg)
        out = overlay.draw(Image.fromarray(frame[:, :, ::-1]), sc, clock=hudmod.clock_text(frames[i]["t"]))
        if not a.no_mark:
            out = overlay.bug(out, sc["dets"])
        out = np.asarray(out)[:, :, ::-1]
        m = meta.get(cid, {"kind": "test", "category": ""})
        label = kind if m["kind"] in ("fire", "smoke") else ("false-alert" if kind == "alert" else "bait-quiet")
        path = os.path.join(a.out, f"{label}_{m['category']}_{cid}{a.suffix}.jpg")
        cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{path}\t{cid}\t{m['kind']}/{m['category']}\tframe {frames[i]['frame']}\t{what}")


if __name__ == "__main__":
    main()
