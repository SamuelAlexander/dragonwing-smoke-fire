"""Zone-aware persistence rule for smoke and fire detections.

The detector fires on single frames, and single frames lie: a sunset, a red
jacket or a puff of steam can score for a moment. The rule only raises an
alert when smoke or flame keeps showing up inside a watched zone:

  * a detection counts for a zone when enough of its box lies inside the zone
    polygon (frame fractions) and its score clears the class's level;
  * each zone keeps a short history per class (fire, smoke) of which frames
    had a counted detection;
  * an episode starts at the first counted detection ("suspect");
  * the zone alerts once when, over the last `fire_s` (or `smoke_s`) seconds,
    at least `min_fraction` of the frames had that class, and the episode is
    at least that old ("alert", with the cause);
  * after `clear_s` seconds with nothing counted the episode ends: "clear" if it
    alerted, "dismissed" if it never did (a flicker, a near miss).
  * optional corroboration: a class seen alone, without the other class in at least
    `corroborate` of the same window's frames, must persist `fire_alone_s` (or
    `smoke_alone_s`) instead. A real fire usually shows both flame and smoke; a lamp
    shows flame only, steam and fog show smoke only. 0 turns it off. Chosen on the
    stock clips (results/eval/rule_sweep.log): fire alone 8 s, smoke alone 10 s.

Plain Python, no GStreamer: the board app calls `update()` once per frame, and
the same code replays logged detections on any machine.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

CLASSES = ("fire", "smoke")


@dataclass
class Config:
    fire_conf: float = 0.35         # per-class score levels (0-1)
    smoke_conf: float = 0.35
    fire_s: float = 3.0             # how long fire must persist
    smoke_s: float = 5.0            # smoke is slower and more ambiguous: longer
    min_fraction: float = 0.7       # share of frames in the window that must have it
    clear_s: float = 10.0           # quiet time that ends an episode
    fire_alone_s: float = 8.0       # persistence for fire with no smoke beside it (0 = fire_s)
    smoke_alone_s: float = 10.0     # persistence for smoke with no fire beside it (0 = smoke_s)
    corroborate: float = 0.2        # share of the window's frames the other class needs
    min_overlap: float = 0.25       # share of a box that must lie inside the zone
    zones: dict = field(default_factory=lambda: {"zone A": [(0, 0), (1, 0), (1, 1), (0, 1)]})


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def overlap(box, poly, n=5):
    """Share of the box (x, y, w, h, frame fractions) inside the polygon, on an n x n grid."""
    x, y, w, h = box
    hits = sum(point_in_poly(x + w * (i + 0.5) / n, y + h * (j + 0.5) / n, poly)
               for i in range(n) for j in range(n))
    return hits / (n * n)


@dataclass
class Det:
    label: str
    score: float                    # 0-1
    box: tuple                      # x, y, w, h as frame fractions


class Zone:
    def __init__(self, name, poly, cfg: Config):
        self.name, self.poly, self.cfg = name, poly, cfg
        self.hist = {c: deque() for c in CLASSES}     # (t, present) per frame
        self.episode_start = None
        self.last_seen = None
        self.alerted = False
        self.alert_cause = None
        self.peak = {c: 0.0 for c in CLASSES}

    def span(self, c, t):
        """Persistence needed for class c now: longer when the other class is absent."""
        cfg = self.cfg
        base = cfg.fire_s if c == "fire" else cfg.smoke_s
        alone = cfg.fire_alone_s if c == "fire" else cfg.smoke_alone_s
        if alone <= 0:
            return base
        other = "smoke" if c == "fire" else "fire"
        seen = [p for tt, p in self.hist[other] if tt >= t - base]
        backed = bool(seen) and sum(seen) / len(seen) >= cfg.corroborate
        return base if backed else max(base, alone)

    def window(self, c, t):
        span = self.span(c, t)
        keep = max(self.cfg.fire_s, self.cfg.smoke_s, self.cfg.fire_alone_s, self.cfg.smoke_alone_s)
        h = self.hist[c]
        while h and h[0][0] < t - keep:
            h.popleft()
        inside = [p for tt, p in h if tt >= t - span]
        frac = sum(inside) / len(inside) if inside else 0.0
        old_enough = self.episode_start is not None and t - self.episode_start >= span
        return frac, span, old_enough

    def update(self, t, dets):
        cfg, events = self.cfg, []
        counted = {c: [d for d in dets if d.label == c and
                       d.score >= (cfg.fire_conf if c == "fire" else cfg.smoke_conf) and
                       overlap(d.box, self.poly) >= cfg.min_overlap] for c in CLASSES}
        for c in CLASSES:
            self.hist[c].append((t, bool(counted[c])))
            if counted[c]:
                self.peak[c] = max(self.peak[c], max(d.score for d in counted[c]))
        any_now = any(counted.values())
        if any_now:
            self.last_seen = t
            if self.episode_start is None:
                self.episode_start = t
                self.alerted = False
                self.peak = {c: max((d.score for d in counted[c]), default=0.0) for c in CLASSES}
                events.append(self._event("suspect", t, counted))
        status = {}
        for c in CLASSES:
            frac, span, old = self.window(c, t)
            status[c] = {"fraction": round(frac, 3), "window_s": span,
                         "progress": round(min(1.0, (t - self.episode_start) / span), 3)
                         if self.episode_start is not None and frac >= cfg.min_fraction else 0.0}
            # alert on a frame that has it: a window that is 80% full only because
            # of what happened before the smoke stopped must not alert
            if not self.alerted and old and frac >= cfg.min_fraction and counted[c]:
                self.alerted = True
                self.alert_cause = c
                ev = self._event("alert", t, counted)
                ev["cause"] = c
                ev["fraction"] = round(frac, 3)
                events.append(ev)
        if self.episode_start is not None and not any_now and t - self.last_seen >= cfg.clear_s:
            events.append(self._event("clear" if self.alerted else "dismissed", t, counted))
            self.episode_start, self.alerted, self.alert_cause = None, False, None
        self.status = {"zone": self.name, "episode": self.episode_start is not None,
                       "alerted": self.alerted, "alert_cause": self.alert_cause, **status,
                       "counted": {c: len(counted[c]) for c in CLASSES}}
        return events

    def _event(self, kind, t, counted):
        return {"event": kind, "zone": self.name, "t": round(t, 3),
                "episode_start": None if self.episode_start is None else round(self.episode_start, 3),
                "duration_s": None if self.episode_start is None else round(t - self.episode_start, 2),
                "peak": {c: round(v, 3) for c, v in self.peak.items()},
                "boxes": [{"label": d.label, "score": round(d.score, 3),
                           "box": [round(v, 4) for v in d.box]}
                          for c in CLASSES for d in counted[c]]}


def zone_view(z, t):
    """What the overlay shows for one zone after an update: state, cause, timer."""
    st = getattr(z, "status", None) or {}
    if not st.get("episode"):
        return {"name": z.name, "state": "clear", "cause": None, "progress": 0.0, "secs": 0.0}
    state = "alert" if st["alerted"] else "counting"
    # an alert keeps the cause that raised it; while counting, show the leader
    cause = st.get("alert_cause") or ("fire" if st["fire"]["fraction"] >= st["smoke"]["fraction"] else "smoke")
    prog = st[cause]["progress"] if state == "counting" else 1.0
    return {"name": z.name, "state": state, "cause": cause, "progress": prog,
            "secs": round(t - z.episode_start, 2)}


class FireMonitor:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.zones = [Zone(n, p, self.cfg) for n, p in self.cfg.zones.items()]

    def update(self, t: float, dets: list[Det]) -> list[dict]:
        events = []
        for z in self.zones:
            events += z.update(t, dets)
        return events

    def state(self) -> list[dict]:
        return [getattr(z, "status", {"zone": z.name}) for z in self.zones]
