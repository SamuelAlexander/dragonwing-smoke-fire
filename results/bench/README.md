# Board numbers (IQ-9075, QIM SDK 2.1 container)

Run 2026-12-10, CPU governor pinned to `performance` on all 8 cores, reset to `schedutil` after.

The model is `models/init/s640_untrained_w8a8.tflite`: YOLOX-s, 640x640, w8a8 from AI Hub. It has
the same graph as the trained model, with untrained heads. Latency does not depend on weight
values, so these are the graph's numbers. The trained model's own runs are further down; the README quotes those.

## Invoke only (`results/bench_log.csv`)
5 warm-up, 50 timed runs, random uint8 input, on the board's own Python (ai-edge-litert 2.4.1) and QNN delegate, outside the container.

    venv/bin/python scripts/board/bench.py --model models/init/s640_untrained_w8a8.tflite --backend htp --label s640-graph-npu-default
    venv/bin/python scripts/board/bench.py --model models/init/s640_untrained_w8a8.tflite --backend htp --perf-mode 1 --label s640-graph-npu-perf1
    venv/bin/python scripts/board/bench.py --model models/init/s640_untrained_w8a8.tflite --backend cpu --threads 8 --label s640-graph-cpu8

| Backend | mean ms | p50 | p90 |
|---|---|---|---|
| NPU (HTP), default perf mode | 5.23 | 5.19 | 5.92 |
| NPU (HTP), htp_performance_mode=1 | 3.27 | 3.27 | 3.30 |
| CPU, XNNPACK, 8 threads | 34.95 | 34.65 | 35.42 |

## End to end (`scripts/smoke_app.py`, in the container)
Clip `5622766.mp4` (Pexels, 1920x1080, 30 fps, 1,199 frames), file in, annotated MP4 out,
not synced to the clock. Pipeline: v4l2h264dec, qtimlvconverter, qtimltflite (HTP, default
perf mode), qtimlpostprocess yolov8, Python alert rules, overlay, v4l2h264enc.

    docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/smoke_app.py \
      --input test-data/clips/5622766.mp4 --output runs/bench_e2e/out.mp4 --events runs/bench_e2e \
      --model models/init/s640_untrained_w8a8.tflite [--overlay native]

| Overlay | run | frames | wall s | FPS end to end | HUD render ms/frame |
|---|---|---|---|---|---|
| HUD (Pillow, qtivcomposer) | 1 | 1199 | 7.42 | 161.5 | 2.76 |
| HUD (Pillow, qtivcomposer) | 2 | 1199 | 7.55 | 158.8 | 2.68 |
| native (qtivoverlay) | 1 | 1199 | 7.28 | 164.7 | n/a |

## The trained model (2026-12-10, 18:59 WIB)

`models/dfire_s640/dfire_s640_w8a8.tflite`, the D-Fire YOLOX-s 640 from `results/train/cloud/`.
Same board, same setup as above; governor pinned to `performance` for these runs and reset
to `schedutil` after.

    venv/bin/python scripts/board/bench.py --model models/dfire_s640/dfire_s640_w8a8.tflite --backend htp --label s640-trained-npu-default
    venv/bin/python scripts/board/bench.py --model models/dfire_s640/dfire_s640_w8a8.tflite --backend htp --perf-mode 1 --label s640-trained-npu-perf1
    venv/bin/python scripts/board/bench.py --model models/dfire_s640/dfire_s640_w8a8.tflite --backend cpu --threads 8 --label s640-trained-cpu8

| Backend | mean ms | p50 | p90 |
|---|---|---|---|
| NPU (HTP), default perf mode | 5.59 | 5.50 | 6.32 |
| NPU (HTP), htp_performance_mode=1 | 3.29 | 3.29 | 3.31 |
| CPU, XNNPACK, 8 threads | 35.32 | 34.40 | 37.30 |

End to end on `5622766.mp4` (1,199 frames), rerun 2026-12-10 19:25 WIB with the governor pinned,
each into its own folder so every figure has its `run.json` (`e2e_hud_1/`, `e2e_hud_2/`, `e2e_native_1/`):

    docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/smoke_app.py \
      --input test-data/clips/5622766.mp4 --output runs/bench_e2e/out.mp4 --events results/bench/e2e_hud_1 \
      --no-snapshots --model models/dfire_s640/dfire_s640_w8a8.tflite [--overlay native]

| Overlay | run | wall s | FPS end to end | HUD render ms/frame |
|---|---|---|---|---|
| HUD (Pillow, qtivcomposer) | 1 | 12.03 | 99.7 | 7.19 |
| HUD (Pillow, qtivcomposer) | 2 | 12.00 | 99.9 | 7.17 |
| native (qtivoverlay) | 1 | 7.55 | 158.8 | n/a |

The first runs, an hour earlier, gave 98.7 and 99.4 FPS (HUD) and 160.7 FPS (native); their
logs were overwritten, so the table quotes the rerun. The stock eval run of the same clip
(governor not pinned) gave 96.4 FPS with the HUD.

Inference barely moved, but the HUD did: 2.7 ms a frame with the untrained heads, 7.2 ms with
the trained model, which draws 7.5 boxes a frame on average, in every one of the 1,199 frames (`results/eval/runs/5622766/`). The
Python HUD's cost grows with what it draws, and at 7.2 ms it caps this clip at about 99 FPS.
The native overlay stays near 161 FPS. The README quotes the trained figures.
