# Stock clip evaluation (IQ-9075, trained YOLOX-s 640 w8a8)

Run 2026-12-10 on the board, in the QIM SDK 2.1 container, default rule (fire 3 s, smoke 5 s, 70% of frames, whole view):

    docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/eval_stock.py run \
      --model models/dfire_s640/dfire_s640_w8a8.tflite --force
    python scripts/eval_stock.py score     # on any computer, from the logged frames

Each `runs/<clip>/` holds `frames.jsonl` (every detection), `events.jsonl` and `run.json`; `scripts/replay.py` rebuilds the events from the frames. Alert snapshots of the four clips marked "eval only, not shown" in `test-data/SOURCES.md`, and of 6527496 (a number plate), are not in the repo.
The snapshot's headline names the class seen in that frame, not the alert's cause: 5622766 reads "Smoke alert" though fire raised it. The app was fixed afterwards; `events.jsonl` has the cause.

**Positives alerted: 13 of 13. Bait false alerts: 5 of 16.**

| Clip | Kind | What | Alerted | Cause | Time to alert (s) |
|---|---|---|---|---|---|
| 10029955 | fire | building | yes | fire | 3.0 |
| 15184523 | fire | small | yes | fire | 3.0 |
| 4116863 | fire | building | yes | fire | 3.0 |
| 41456712 | fire | building | yes | fire | 3.0 |
| 5423095 | fire | small | yes | fire | 6.21 |
| 5622766 | fire | building | yes | fire | 3.0 |
| 7533265 | fire | wildfire | yes | fire | 3.0 |
| 15184525 | smoke | wildfire | yes | smoke | 5.0 |
| 29702250 | smoke | wildfire | yes | smoke | 5.0 |
| 34576404 | smoke | small | yes | smoke | 5.0 |
| 39181393 | smoke | plume | yes | smoke | 5.0 |
| 4028453 | smoke | plume | yes | smoke | 5.0 |
| 41196020 | smoke | building | yes | fire | 3.0 |
| 10256007 | bait | lights | no |  |  |
| 14106695 | bait | red-clothing | no |  |  |
| 2004881 | bait | orange | no |  |  |
| 27896296 | bait | clouds | no |  |  |
| 31794185 | bait | dust | yes | smoke | 6.8 |
| 34663220 | bait | fog | yes | smoke | 5.0 |
| 3592541 | bait | sunset | no |  |  |
| 41024231 | bait | steam | yes | smoke | 5.0 |
| 4208220 | bait | lights | yes | fire | 10.46 |
| 4543121 | bait | sunset | no |  |  |
| 5382693 | bait | orange | no |  |  |
| 5835662 | bait | steam | no |  |  |
| 6269862 | bait | steam | no |  |  |
| 6527496 | bait | steam | yes | smoke | 5.0 |
| 7029584 | bait | fog | no |  |  |
| 32243438 | sparks | welding | no |  |  |

The five false alerts: dust in a warehouse (smoke, after 6.8 s), fog over fields (smoke, 5.0 s), steam from a stone structure and steam on a street at night (smoke, 5.0 s each), and a flashing orange traffic light (fire, after 10.5 s). The welding sparks clip did not alert.

## Rule change: corroboration (2026-12-10, after this run)

The five false alerts above were each one class alone: smoke with no fire (dust, fog,
two steam clips) or fire with no smoke (the traffic light). Real fires here mostly show
both. So the rule now asks a class seen alone, without the other class in at least 20% of
the same window's frames, to persist longer: fire alone 8 s, smoke alone 10 s. With the
other class beside it, fire keeps 3 s and smoke 5 s.

Variants, re-scored from the logged detections of this run (`rule_sweep.log`):

    python scripts/sweep_rules.py results/eval/runs > results/eval/rule_sweep.log

| Rule | Fire and smoke clips alerted | Bait false alerts | Median, slowest time to alert |
|---|---|---|---|
| Fire 3 s, smoke 5 s (the run above) | 13 of 13 | 5 of 16 | 3.0 s, 6.2 s |
| Smoke 8 s | 12 of 13 | 4 of 16 | 3.0 s, 8.0 s |
| 85% of frames instead of 70% | 13 of 13 | 4 of 16 | 3.0 s, 24.2 s |
| Fire alone 8 s | 13 of 13 | 4 of 16 | 3.0 s, 6.2 s |
| Fire alone 8 s, smoke alone 8 s | 12 of 13 | 3 of 16 | 3.0 s, 8.0 s |
| **Fire alone 8 s, smoke alone 10 s (shipped)** | **12 of 13** | **2 of 16** | 3.0 s, 10.0 s |

Per clip under the shipped rule: `score_corroborated.md` and `summary_corroborated.json`.
The miss is 34576404, a small smoke clip that is 6.0 s long: smoke alone cannot reach a
10 s window before it ends. The two false alerts left are steam (41024231, 6527496).

The 8 s and 10 s were picked on these same 29 clips, so 2 of 16 is a fit, not a test.

`new_rule_board/` is the board check of the shipped rule (the app's new defaults) on four
clips, run the same evening: steam 6527496 alerts at 10.0 s, the traffic light 4208220
stays quiet, smoke 15184525 alerts at 10.0 s, fire 10029955 at 3.0 s, each the same as
the offline re-score, and `replay.py` rebuilds every board event from the frames.

    # the four clips linked into test-data/clips_newrule on the board, then
    docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/eval_stock.py run \
      --clips test-data/clips_newrule --out runs/newrule --model models/dfire_s640/dfire_s640_w8a8.tflite
    python scripts/replay.py results/eval/new_rule_board/*
