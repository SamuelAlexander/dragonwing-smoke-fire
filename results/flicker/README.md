# Flicker test: a 1 s flame must not alert, a 10 s fire must alert once

Run 2026-12-10 on the IQ-9075, trained YOLOX-s 640 w8a8, default rule (fire 3 s, smoke 5 s,
70% of frames, clear after 10 s), whole view as the zone, MQTT to the board's mosquitto.

The clip (43 s, 1080p30) is cut from two Pexels clips:

    python scripts/make_flicker_clip.py ~/Datasets/smoke-fire-stock --calm 5382693 --fire 7533265 \
      --fire-at 2 --out ~/Datasets/smoke-fire-stock/h264/flicker_test.mp4

| Seconds | Content |
|---|---|
| 0 to 8 | autumn leaves (5382693; zero detections in all 742 frames of the stock run) |
| 8 to 9 | wildfire (7533265 from 2 s): the flicker |
| 9 to 21 | autumn leaves |
| 21 to 31 | wildfire (7533265 from 3 s): ten seconds of fire |
| 31 to 43 | autumn leaves |

On the board:

    mosquitto_sub -h localhost -t 'smokefire/#' -v > mqtt.log &
    docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/smoke_app.py \
      --input test-data/flicker_test.mp4 --output runs/flicker/out.mp4 --events results/flicker \
      --model models/dfire_s640/dfire_s640_w8a8.tflite --mqtt localhost

## Events (`events.jsonl`, the same five on MQTT in `mqtt.log`)

| t (s) | Event | Note |
|---|---|---|
| 8.07 | suspect | the 1 s flicker starts the timer |
| 19.03 | dismissed | no alert: the flicker never lasted 3 s |
| 21.10 | suspect | the 10 s fire starts |
| 24.10 | alert | after 3.0 s, cause fire, one snapshot (`alert_01_fire_whole-view.jpg`) |
| 41.07 | clear | 10 s after the fire left the view |

`mqtt.log` also has one `smokefire/cam-01/status` message a second (43 in all).

A first attempt used the fog clip 34663220 as the calm footage. The model sees smoke in that fog,
so the zone was already in alert when the flicker came; that clip is one of the bait false
alerts in `results/eval/`.
