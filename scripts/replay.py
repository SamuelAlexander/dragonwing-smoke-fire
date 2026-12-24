"""Replay a board run's logged detections through the alert rule, on any machine.

    python scripts/replay.py RUN_DIR [RUN_DIR ...]            # check: same events as the board
    python scripts/replay.py RUN_DIR --set smoke_s=8 --print  # what-if with other rule settings

RUN_DIR is a smoke_app.py --events folder: frames.jsonl (every detection the
post-processor passed, per frame), events.jsonl (what the board raised) and
run.json (the rule settings it used). With no --set, the replayed events must
match the board's (kind, zone, cause, frame); the exit code says whether they do.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fire_rules import Config, Det, FireMonitor, zone_view  # noqa: E402


def load_cfg(run_dir, overrides=()):
    with open(os.path.join(run_dir, "run.json")) as f:
        rule = dict(json.load(f)["rule"])
    rule["zones"] = {k: [tuple(p) for p in v] for k, v in rule["zones"].items()}
    # runs recorded before corroboration existed ran without it
    rule.setdefault("fire_alone_s", 0.0)
    rule.setdefault("smoke_alone_s", 0.0)
    for kv in overrides:
        k, v = kv.split("=", 1)
        rule[k] = float(v)
    return Config(**rule)


def replay(run_dir, cfg):
    mon, out = FireMonitor(cfg), []
    with open(os.path.join(run_dir, "frames.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            dets = [Det(d["label"], d["score"], tuple(d["box"])) for d in r["dets"]]
            for e in mon.update(r["t"], dets):
                e["frame"] = r["frame"]
                out.append(e)
    return out


def load_frames(run_dir):
    """The run's logged frames, with each alerting zone's cause set to the cause of its alert.

    Runs logged before the app kept the alert's cause name the class that leads right now,
    so an alert raised by fire could read "Smoke alert" a few seconds later."""
    with open(os.path.join(run_dir, "frames.jsonl")) as f:
        frames = [json.loads(line) for line in f]
    events = {}
    with open(os.path.join(run_dir, "events.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            events.setdefault(e.get("frame"), []).append(e)
    cause = {}
    for r in frames:
        for e in events.get(r["frame"], []):
            if e["event"] == "alert":
                cause[e["zone"]] = e["cause"]
            elif e["event"] in ("clear", "dismissed"):
                cause.pop(e["zone"], None)
        for z in r["zones"]:
            if z.get("state") == "alert" and z["name"] in cause:
                z["cause"] = cause[z["name"]]
    return frames


def rescore_frames(run_dir, cfg):
    """The run's logged frames with each zone's state recomputed under another rule
    (cfg), and that rule's events: what the overlay would have shown had the board
    run it. The detections are the board's own."""
    mon, events = FireMonitor(cfg), []
    with open(os.path.join(run_dir, "frames.jsonl")) as f:
        frames = [json.loads(line) for line in f]
    for r in frames:
        dets = [Det(d["label"], d["score"], tuple(d["box"])) for d in r["dets"]]
        for e in mon.update(r["t"], dets):
            e["frame"] = r["frame"]
            events.append(e)
        r["zones"] = [zone_view(z, r["t"]) for z in mon.zones]
    return frames, events


def key(e):
    return (e["event"], e["zone"], e.get("cause"), e["frame"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    ok = True
    for run in a.runs:
        events = replay(run, load_cfg(run, a.set))
        if a.print:
            for e in events:
                print(run, e["event"], e["zone"], e.get("cause") or "", f"t={e['t']}", f"frame={e['frame']}")
        if a.set:
            continue
        with open(os.path.join(run, "events.jsonl")) as f:
            board = [json.loads(line) for line in f]
        same = [key(e) for e in events] == [key(e) for e in board]
        ok &= same
        print(f"{'ok  ' if same else 'DIFF'} {run}: {len(board)} board events, {len(events)} replayed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
