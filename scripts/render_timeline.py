"""Timeline of what the detector saw and what the alert rule decided, for the README.

Replays a board run (frames.jsonl, run.json) through the rule and draws, on one
time axis, for the first zone:

  fire, smoke   the best score per frame (dots), the class's level (dashed),
                shading where a detection counted (score over the level, in the zone)
  window        share of the last 3 s (fire) or 5 s (smoke) with a counted
                detection, against the 70% the rule needs
Brand v4, round 5 (brand/charts.py): the README chart, 1600 x 900 on the low ground, fire in
copper and smoke in bone (the series order). The zone's state is a band behind the data over
every row's full height, with its word in the top row: amber "Suspect" while the rule's timer
runs, red "Fire alert" (or "Smoke alert", the cause) from the alert until the episode clears.
Where an episode ends, its end ("Dismissed", never alerted, or "All clear") sits in green at
the band's right edge in the bottom row.

    .venv/bin/python scripts/render_timeline.py results/eval/runs/5622766 \
        -o images/timeline-5622766.png [--start 0 --end 30] [--set smoke_s=8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brand_tokens as T  # noqa: E402
from fire_rules import Det, FireMonitor, overlap  # noqa: E402
from replay import load_cfg  # noqa: E402

TOP = 2.6       # the fire row's y range: the scores reach 0.8, the bands' words take two rows above them

NAMES = {"suspect": "suspect", "alert": "ALERT", "clear": "clear", "dismissed": "dismissed"}


def hexc(c):
    return "#%02X%02X%02X" % c


def collect(run_dir, overrides):
    cfg = load_cfg(run_dir, overrides)
    mon = FireMonitor(cfg)
    z = mon.zones[0]
    rows, events = [], []
    with open(os.path.join(run_dir, "frames.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            dets = [Det(d["label"], d["score"], tuple(d["box"])) for d in r["dets"]]
            for e in mon.update(r["t"], dets):
                events.append(e)
            st = z.status
            best = {c: max([d.score for d in dets if d.label == c], default=np.nan) for c in ("fire", "smoke")}
            state = 0 if not st["episode"] else (2 if st["alerted"] else 1)
            rows.append((r["t"], best["fire"], best["smoke"], st["counted"]["fire"] > 0,
                         st["counted"]["smoke"] > 0, st["fire"]["fraction"], st["smoke"]["fraction"], state))
    return np.array(rows, dtype=float), events, cfg, z.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="What the detector saw, and when the rule fired")
    ap.add_argument("--subtitle", default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    import charts as C
    from matplotlib.ticker import PercentFormatter
    from matplotlib.transforms import blended_transform_factory

    d, events, cfg, zone = collect(a.run, a.set)
    t = d[:, 0] - d[0, 0]
    t0 = d[0, 0]
    sel = np.ones(len(t), bool)
    if a.start is not None:
        sel &= t >= a.start
    if a.end is not None:
        sel &= t <= a.end
    d, t = d[sel], t[sel]
    events = [dict(e, t=e["t"] - t0) for e in events if t[0] <= e["t"] - t0 <= t[-1]]
    cause = next((e["cause"] for e in events if e["event"] == "alert"), "fire")
    spec = {1: ("warn", "Suspect"), 2: ("alert", f"{cause.capitalize()} alert")}
    ends = [(e["t"], "Dismissed" if e["event"] == "dismissed" else "All clear")
            for e in events if e["event"] in ("dismissed", "clear")]
    hx = C.hexc
    tick = C.px(26)

    def plot(fig, axes):
        axes = axes[:, 0]
        fig.subplots_adjust(hspace=0.2)
        # every band carries its word; the alert's word is placed first, so it keeps the top row and
        # a narrow band's word (the second Suspect, 3 s wide) is the one that moves a row lower
        rs = sorted(C.runs(t, d[:, 7].astype(int), spec), key=lambda r: r[2] != "alert")
        for k, ax in enumerate(axes):
            ax.set_xlim(t[0], t[-1])
            C.bands(ax, rs, words=k == 0)
            ax.tick_params(labelsize=tick)
        for ax, col, label, level, colour in ((axes[0], 1, "fire score", cfg.fire_conf, T.ACCENT),
                                              (axes[1], 2, "smoke score", cfg.smoke_conf, T.TEXT)):
            ax.scatter(t, d[:, col], s=C.px(5) ** 2, color=hx(colour), lw=0, zorder=3)
            ax.axhline(level, color=hx(T.HAZE), lw=C.px(2), ls=(0, (6, 4)), zorder=2)
            ax.text(t[-1], level + 0.04, f"counts above {level:.2f}", color=hx(T.TEXT_2), fontsize=C.px(22),
                    va="bottom", ha="right", zorder=4)
            ax.set_ylim(0, TOP if ax is axes[0] else 1.1)   # the top row keeps two rows of headroom for the bands' words
            ax.set_yticks([0.5, 1])                      # 0 is the baseline: no label to crowd the row below
            ax.set_ylabel(label.replace(" ", "\n"), color=hx(T.TEXT_2), fontsize=tick, rotation=0,
                          ha="right", va="center", linespacing=1.1)
        ax = axes[2]
        ax.plot(t, d[:, 5], color=hx(T.ACCENT), lw=C.px(3.5), zorder=3)
        ax.plot(t, d[:, 6], color=hx(T.TEXT), lw=C.px(3), zorder=3)
        ax.axhline(cfg.min_fraction, color=hx(T.HAZE), lw=C.px(2), ls=(0, (6, 4)), zorder=2)
        ax.text(t[-1], cfg.min_fraction + 0.04, f"alert needs {cfg.min_fraction:.0%}", color=hx(T.TEXT_2),
                fontsize=C.px(22), va="bottom", ha="right", zorder=4)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("frames\nwith it", color=hx(T.TEXT_2), fontsize=tick, rotation=0, ha="right", va="center",
                      linespacing=1.1)
        # the series named at the left end, over the calm stretch before the first band
        ax.text(t[0] + 0.3, 0.36, f"fire, last {cfg.fire_s:g} s", color=hx(T.ACCENT), fontsize=C.px(24),
                fontweight="bold", va="bottom", ha="left", zorder=4)
        ax.text(t[0] + 0.3, 0.08, f"smoke, last {cfg.smoke_s:g} s", color=hx(T.TEXT), fontsize=C.px(24),
                fontweight="bold", va="bottom", ha="left", zorder=4)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for te, word in ends:                           # how each episode ended, at its band's right edge
            ax.annotate(word, (te, 0.42), xycoords=tr, xytext=(C.px(-12), 0), textcoords="offset points",
                        ha="right", va="center", fontsize=C.px(24), fontweight="bold", color=hx(T.OK), zorder=7,
                        bbox=dict(boxstyle=f"square,pad={6 / 24:.2f}", fc=hx(T.INK), ec="none", lw=0))
        ax.set_xlabel("seconds", color=hx(T.TEXT_2), fontsize=tick)
        for ax in axes:
            ax.yaxis.set_label_coords(-0.07, 0.5 if ax is not axes[0] else 0.3)

    sub = a.subtitle + ". " if a.subtitle else ""
    caption = f"{sub}Behind the scores: amber while the rule suspects, red from the alert until it clears"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    C.chart(a.out, a.title, caption, [f"Board detections, {zone}", "results/flicker" if "flicker" in a.run
                                      else os.path.relpath(a.run, os.path.dirname(HERE))],
            plot, seed=4, left=220, bottom=96, top=14,
            grid=dict(nrows=3, ncols=1, sharex="col", height_ratios=[TOP, 1.1, 1.15]))
    print(f"{a.out}: {len(t)} frames, events: " +
          ", ".join(f"{e['event']}@{e['t']:.2f}" for e in events))


if __name__ == "__main__":
    main()
