"""Unit tests for the persistence rule: python -m unittest discover scripts/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fire_rules import Config, Det, FireMonitor  # noqa: E402

FPS = 25
FIRE = Det("fire", 0.8, (0.4, 0.4, 0.1, 0.1))
SMOKE = Det("smoke", 0.6, (0.3, 0.2, 0.3, 0.3))


# the base timing (fire 3 s, smoke 5 s), with corroboration off; TestCorroboration turns it on
BASE = dict(fire_alone_s=0.0, smoke_alone_s=0.0)


def run(seq, cfg=None):
    """seq: list of (seconds, dets or callable(frame_index) -> dets)."""
    m, t, events = FireMonitor(cfg or Config(**BASE)), 0.0, []
    for secs, dets in seq:
        for i in range(int(secs * FPS)):
            d = dets(i) if callable(dets) else dets
            events += [dict(e, at=round(t, 2)) for e in m.update(t, d)]
            t += 1 / FPS
    return events


def kinds(events):
    return [e["event"] for e in events]


class TestRule(unittest.TestCase):
    def test_steady_fire_alerts_once_then_clears(self):
        ev = run([(10, [FIRE]), (12, [])])
        self.assertEqual(kinds(ev), ["suspect", "alert", "clear"])
        alert = ev[1]
        self.assertEqual(alert["cause"], "fire")
        self.assertAlmostEqual(alert["at"], 3.0, delta=0.1)

    def test_one_second_flicker_is_dismissed(self):
        ev = run([(1, [FIRE]), (12, [])])
        self.assertEqual(kinds(ev), ["suspect", "dismissed"])

    def test_half_the_frames_is_not_enough(self):
        ev = run([(10, lambda i: [FIRE] if i % 2 else []), (12, [])])
        self.assertNotIn("alert", kinds(ev))

    def test_short_gaps_still_alert(self):
        # detector misses 1 frame in 5: 80% of frames, above the 70% level
        ev = run([(6, lambda i: [] if i % 5 == 0 else [FIRE])])
        self.assertIn("alert", kinds(ev))

    def test_outside_the_zone_is_ignored(self):
        cfg = Config(**BASE, zones={"left half": [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]})
        right = Det("fire", 0.9, (0.7, 0.4, 0.1, 0.1))
        self.assertEqual(run([(10, [right])], cfg), [])

    def test_smoke_needs_longer(self):
        self.assertNotIn("alert", kinds(run([(4, [SMOKE]), (12, [])])))
        ev = run([(6, [SMOKE])])
        self.assertEqual([e.get("cause") for e in ev if e["event"] == "alert"], ["smoke"])

    def test_low_scores_do_not_count(self):
        weak = Det("fire", 0.2, (0.4, 0.4, 0.1, 0.1))
        self.assertEqual(run([(10, [weak])]), [])

    def test_episode_rearms_after_clear(self):
        ev = run([(5, [FIRE]), (11, []), (5, [FIRE])])
        self.assertEqual(kinds(ev), ["suspect", "alert", "clear", "suspect", "alert"])


class TestCorroboration(unittest.TestCase):
    """Defaults: fire alone needs 8 s, smoke alone 10 s; together they keep 3 s and 5 s."""

    def alert_at(self, dets):
        ev = run([(14, dets), (12, [])], Config())
        alerts = [e for e in ev if e["event"] == "alert"]
        return alerts[0]["at"] if alerts else None, alerts[0]["cause"] if alerts else None

    def test_fire_with_smoke_keeps_3_s(self):
        at, cause = self.alert_at([FIRE, SMOKE])
        self.assertAlmostEqual(at, 3.0, delta=0.1)
        self.assertEqual(cause, "fire")

    def test_fire_alone_needs_8_s(self):
        at, _ = self.alert_at([FIRE])
        self.assertAlmostEqual(at, 8.0, delta=0.1)

    def test_smoke_alone_needs_10_s(self):
        at, cause = self.alert_at([SMOKE])
        self.assertAlmostEqual(at, 10.0, delta=0.1)
        self.assertEqual(cause, "smoke")

    def test_a_little_smoke_is_enough(self):
        # smoke in 1 frame of 4 (25%) backs the fire up: over the 20% level
        at, _ = self.alert_at(lambda i: [FIRE, SMOKE] if i % 4 == 0 else [FIRE])
        self.assertAlmostEqual(at, 3.0, delta=0.1)

    def test_alert_keeps_its_cause(self):
        m = FireMonitor(Config())
        t = 0.0
        for i in range(int(4 * FPS)):          # fire and smoke: fire alert at 3 s
            m.update(t, [FIRE, SMOKE]); t += 1 / FPS
        for i in range(int(4 * FPS)):          # then smoke only, still in the alert
            m.update(t, [SMOKE]); t += 1 / FPS
        self.assertEqual(m.state()[0]["alert_cause"], "fire")

    def test_smoke_joining_shortens_the_wait(self):
        # fire alone for 2 s, then smoke joins: fire is backed from then on and alerts at
        # 3 s of episode, well before the 8 s it needs alone
        at, _ = self.alert_at(lambda i: [FIRE] if i < 2 * FPS else [FIRE, SMOKE])
        self.assertLess(at, 8.0)
        self.assertGreaterEqual(at, 3.0)

    def test_smoke_leaving_brings_back_the_long_wait(self):
        # smoke for the first 0.4 s only (13% of the 3 s window, under 20%), then fire
        # alone: no alert before 8 s
        at, _ = self.alert_at(lambda i: [FIRE, SMOKE] if i < 0.4 * FPS else [FIRE])
        self.assertGreaterEqual(at, 8.0 - 0.1)

    def test_one_alone_window_off(self):
        # smoke_alone_s=0: smoke alone keeps 5 s, fire alone still waits 8 s
        cfg = Config(smoke_alone_s=0.0)
        ev = run([(14, [SMOKE]), (12, [])], cfg)
        self.assertAlmostEqual([e for e in ev if e["event"] == "alert"][0]["at"], 5.0, delta=0.1)
        ev = run([(14, [FIRE]), (12, [])], cfg)
        self.assertAlmostEqual([e for e in ev if e["event"] == "alert"][0]["at"], 8.0, delta=0.1)

    def test_cause_resets_after_clear(self):
        from fire_rules import zone_view
        m, t = FireMonitor(Config()), 0.0
        for seq, secs in (([FIRE, SMOKE], 4), ([], 12)):
            for _ in range(int(secs * FPS)):
                m.update(t, seq); t += 1 / FPS
        z = m.zones[0]
        self.assertIsNone(m.state()[0]["alert_cause"])
        self.assertEqual(zone_view(z, t)["state"], "clear")
        for _ in range(int(2 * FPS)):          # a new episode, smoke only: counting, smoke
            m.update(t, [SMOKE]); t += 1 / FPS
        v = zone_view(z, t)
        self.assertEqual((v["state"], v["cause"]), ("counting", "smoke"))


if __name__ == "__main__":
    unittest.main()
