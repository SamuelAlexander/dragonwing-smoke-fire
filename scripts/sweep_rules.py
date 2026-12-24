"""Re-score every stock clip under several rule settings, from the board's logged detections.

Each variant is a set of overrides on the rule's Config (scripts/fire_rules.py). For each it
replays all runs and reports: fire and smoke clips that alerted, bait clips that alerted,
and the time from the clip's first frame to the first alert on the clips that alerted.
The detections are the board's own (frames.jsonl); only the rule changes.

    python scripts/sweep_rules.py results/eval/runs > results/eval/rule_sweep.log
"""
import csv
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import load_cfg, replay  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VARIANTS = [
    ("first rule (fire 3 s, smoke 5 s)", []),
    ("smoke 8 s", ["smoke_s=8"]),
    ("85% of frames instead of 70%", ["min_fraction=0.85"]),
    ("fire alone 8 s", ["fire_alone_s=8"]),
    ("smoke alone 8 s", ["smoke_alone_s=8"]),
    ("fire alone 8 s + smoke alone 8 s", ["fire_alone_s=8", "smoke_alone_s=8"]),
    ("fire alone 8 s + smoke alone 10 s", ["fire_alone_s=8", "smoke_alone_s=10"]),
    ("fire alone 10 s + smoke alone 10 s", ["fire_alone_s=10", "smoke_alone_s=10"]),
]


def main():
    runs_dir = sys.argv[1]
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "test-data", "stock", "clips.csv")))}
    runs = sorted(d for d in os.listdir(runs_dir) if os.path.exists(os.path.join(runs_dir, d, "frames.jsonl")))
    print(f"command: python scripts/sweep_rules.py {runs_dir}")
    print("variant\tfire_smoke_alerted\tbait_false_alerts\tmedian_s\tmax_s\tmissed\tfalse_alerts\tdelays")
    for name, sets in VARIANTS:
        pos = bait = pos_hit = bait_hit = 0
        delays, missed, false = [], [], []
        per = {}
        for cid in runs:
            run = os.path.join(runs_dir, cid)
            alerts = [e for e in replay(run, load_cfg(run, sets)) if e["event"] == "alert"]
            with open(os.path.join(run, "frames.jsonl")) as f:
                t0 = json.loads(f.readline())["t"]          # delays from the clip's first frame
            positive = meta[cid]["kind"] in ("fire", "smoke")
            pos += positive
            bait += not positive
            if alerts:
                per[cid] = alerts[0]["t"] - t0
                if positive:
                    pos_hit += 1
                    delays.append(alerts[0]["t"] - t0)
                else:
                    bait_hit += 1
                    false.append(f"{cid}:{meta[cid]['category']}")
            elif positive:
                missed.append(f"{cid}:{meta[cid]['category']}")
        print("\t".join([name, f"{pos_hit} of {pos}", f"{bait_hit} of {bait}",
                         f"{st.median(delays):.1f}" if delays else "-", f"{max(delays):.1f}" if delays else "-",
                         ",".join(missed) or "-", ",".join(false) or "-",
                         json.dumps({k: round(v, 2) for k, v in per.items()})]))


if __name__ == "__main__":
    main()
