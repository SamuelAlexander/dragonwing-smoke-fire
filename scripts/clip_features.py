"""Per-clip features of the logged detections, to see what separates true alerts from bait.

For each eval run: share of frames with a smoke or fire detection over the class's level,
median score, median box area, how much the best box moves and changes size, and how often
fire and smoke appear together. Prints a table; used to pick rule changes to try.

    python scripts/clip_features.py results/eval/runs > results/eval/clip_features.log
"""
import json
import statistics as st
import sys
from pathlib import Path

LEVEL = 0.35


def best(dets, label):
    c = [d for d in dets if d["label"] == label and d["score"] >= LEVEL]
    return max(c, key=lambda d: d["score"]) if c else None


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def features(run):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    meta = json.load(open(run / "run.json"))
    out = {"clip": run.name, "frames": len(frames)}
    both = sum(1 for f in frames if best(f["dets"], "fire") and best(f["dets"], "smoke"))
    for label in ("smoke", "fire"):
        seq = [best(f["dets"], label) for f in frames]
        hit = [d for d in seq if d]
        out[f"{label}_frac"] = len(hit) / len(frames)
        out[f"{label}_score"] = st.median(d["score"] for d in hit) if hit else 0.0
        out[f"{label}_area"] = st.median(d["box"][2] * d["box"][3] for d in hit) if hit else 0.0
        # frame-to-frame stability of the best box: median IoU between consecutive hits
        pairs = [(a, b) for a, b in zip(seq, seq[1:]) if a and b]
        out[f"{label}_iou"] = st.median(iou(a["box"], b["box"]) for a, b in pairs) if pairs else 0.0
        # spread of the box area over the clip: max / min of a rolling median (growth)
        areas = [d["box"][2] * d["box"][3] for d in hit]
        out[f"{label}_growth"] = (max(areas) / max(min(areas), 1e-6)) if areas else 0.0
    out["both_frac"] = both / len(frames)
    out["alerts"] = meta.get("alerts")
    return out


def main():
    runs = sorted(p for p in Path(sys.argv[1]).iterdir() if (p / "frames.jsonl").exists())
    cols = ["clip", "frames", "alerts", "smoke_frac", "smoke_score", "smoke_area", "smoke_iou",
            "fire_frac", "fire_score", "fire_area", "fire_iou", "both_frac"]
    print("\t".join(cols))
    for r in runs:
        f = features(r)
        print("\t".join(f"{f[c]:.3f}" if isinstance(f[c], float) else str(f[c]) for c in cols))


if __name__ == "__main__":
    main()
