"""Score the alert rule on the stock clips: every fire or smoke clip should alert,
bait clips should not.

On the board, in the container (one smoke_app.py run per clip, whole frame watched):
    python3 scripts/eval_stock.py run --clips test-data/clips --out results/eval/runs \
        --model models/dfire_s640/dfire_s640_w8a8.tflite
On any machine, from the logged runs (replays the rule, so --set tries other settings):
    python scripts/eval_stock.py score --runs results/eval/runs [--set smoke_s=8]

`score` writes results/eval/summary.json and prints a Markdown table: per clip, the
kind (fire, smoke, bait, sparks), whether it alerted, the cause and the time to alert.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def clips_meta():
    with open(os.path.join(ROOT, "test-data/stock/clips.csv"), newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def run(a):
    for path in sorted(glob.glob(os.path.join(a.clips, "*.mp4"))):
        cid = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(a.out, cid)
        if os.path.exists(os.path.join(out, "run.json")) and not a.force:
            continue
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "smoke_app.py"), "--input", path,
               "--output", os.path.join(out, "out.mp4"), "--events", out, "--model", a.model, *a.extra]
        r = subprocess.run(cmd, capture_output=True, text=True)
        line = next((l for l in r.stdout.splitlines() if l.startswith("SUMMARY")), f"FAILED rc={r.returncode}")
        print(cid, line[:200], flush=True)


def score(a):
    from replay import load_cfg, replay
    meta = clips_meta()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        cid = os.path.basename(d)
        if not os.path.exists(os.path.join(d, "frames.jsonl")):
            continue
        m = meta.get(cid, {"kind": "test", "category": "", "title": cid})
        events = replay(d, load_cfg(d, a.set))
        alerts = [e for e in events if e["event"] == "alert"]
        dismissed = [e for e in events if e["event"] == "dismissed"]
        with open(os.path.join(d, "frames.jsonl")) as f:
            frames = [json.loads(l) for l in f]
        t0 = frames[0]["t"] if frames else 0.0
        rows.append({"id": cid, "kind": m["kind"], "category": m["category"], "title": m["title"],
                     "frames": len(frames), "alerts": len(alerts),
                     "first_alert_s": round(alerts[0]["t"] - t0, 2) if alerts else None,
                     "causes": sorted({e["cause"] for e in alerts}),
                     "dismissed": len(dismissed)})
    pos = [r for r in rows if r["kind"] in ("fire", "smoke")]
    bait = [r for r in rows if r["kind"] in ("bait", "sparks")]
    summary = {"rule_overrides": a.set,
               "positives": len(pos), "positives_alerted": sum(r["alerts"] > 0 for r in pos),
               "bait": len(bait), "bait_false_alerts": sum(r["alerts"] > 0 for r in bait),
               "clips": rows}
    # the board run's own summary is never overwritten by a what-if; name another file for that
    if not a.set or a.summary != "results/eval/summary.json":
        os.makedirs(os.path.dirname(a.summary), exist_ok=True)
        with open(a.summary, "w") as f:
            json.dump(summary, f, indent=1)
    print("| Clip | Kind | What | Alerted | Cause | Time to alert (s) |")
    print("|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["kind"] not in ("fire", "smoke"), r["kind"], r["id"])):
        print(f"| {r['id']} | {r['kind']} | {r['category']} | {'yes' if r['alerts'] else 'no'} | "
              f"{', '.join(r['causes']) or ''} | {r['first_alert_s'] if r['first_alert_s'] is not None else ''} |")
    print(f"\npositives alerted {summary['positives_alerted']}/{summary['positives']}, "
          f"bait false alerts {summary['bait_false_alerts']}/{summary['bait']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--clips", default="test-data/clips")
    r.add_argument("--out", default="results/eval/runs")
    r.add_argument("--model", required=True)
    r.add_argument("--force", action="store_true")
    r.add_argument("extra", nargs="*", help="more smoke_app.py arguments, after --")
    s = sub.add_parser("score")
    s.add_argument("--runs", default="results/eval/runs")
    s.add_argument("--summary", default="results/eval/summary.json")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
