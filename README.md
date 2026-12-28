# Train your own smoke and fire detector and run it in Qualcomm IMSDK

Train YOLOX on 21,000 open images, run it on the NPU (5.59 ms inference a frame), and send an MQTT alert when smoke or fire persists.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04; a computer or a rented GPU for training  
**Software:** Qualcomm IMSDK 2.1 (the Docker image with its Python App Builder), Qualcomm AI Hub, YOLOX 0.3  
**Model:** YOLOX trained on the D-Fire dataset, compiled to w8a8 with AI Hub; you train the weights yourself, none are shipped  
**Difficulty:** Intermediate  
**Time:** About 3 hours of your own (an estimate), plus about 2 hours of GPU training  
**No board yet?** Step 8 replays the board's detections through the alert rule on any computer  
**Repository:** https://github.com/SamuelAlexander/dragonwing-smoke-fire

![Four panels of one burning building: the letterboxed square the NPU sees, every box the model finds, the boxes the rule counts, and the overlay with the fire alert raised](images/hero.gif)

*The same burning roof at four stages, all drawn from the board's own log: the square the NPU sees, every box over 20%, the boxes that clear the class's level, and the rule's timer, which raises the alert after 3 seconds of fire with smoke beside it.*

> **This is not a smoke detector.** It is a camera-based early warning that can add to certified smoke and heat detectors, never replace them. It misses fires it cannot see, it has not been tested against any fire-safety standard, and every number below comes from test images and video clips, not from real fires in a building.

## The problem

A ceiling smoke detector in a tall factory hall waits for smoke to rise, spread and reach it. In a space with high ceilings, air handling or open doors, that can take minutes, while a camera on the same wall may see the smoke or the flame sooner. I have not tested the two side by side. Many sites already have the cameras.

Qualcomm's AI Hub model zoo had no fire model when I built this (December 2026), so this guide trains one. That makes it a "bring your own detector" guide as much as a fire guide: the same steps turn any YOLOX model you train into something IMSDK runs on the NPU, decodes with its own post-processor and hands to your Python code.

What you'll learn:

- Training YOLOX on an open dataset, on a computer or a rented GPU, and measuring it on the dataset's test split
- Exporting it with AI Hub so IMSDK's own `qtimlpostprocess module=yolov8` can decode it, with no custom decoder
- Checking that the NPU sees what the CPU sees: the same 20 test images through both, box by box
- Turning single-frame detections into one alert: a zone, a persistence timer, why a flicker must not count, and why fire with no smoke should wait longer
- Testing the rule honestly on stock video: real fires that must alert, and bait (steam, fog, sunsets, a lava lamp) that must not

## How it works

![How it works, in panels of one card per step with where it runs. Left, the video file (a frame of a burning roof) and the model, trained once: train.py on a GPU and AI Hub's 8-bit compile in the cloud. Middle, the IQ-9075 in IMSDK: v4l2h264dec decodes the video, then beside the video's path qtimlvconverter resizes each frame on the GPU (its default engine, gles), qtimltflite runs YOLOX on the NPU and qtimlpostprocess turns its output into boxes; fire_rules.py, tagged as your code, times how long smoke and fire stay in each zone, its rule written in amber and red: seen, the timer runs, then 70% of 3 s raises the alert, or 8 s for fire seen alone. qtimsgpub publishes each event over MQTT (a red arrow), qtivcomposer lays the boxes over the video and v4l2h264enc encodes it. Right, the control room's MQTT messages, newest first: a solid red Fire alert card with a crop of the fire and its 3.0 s, an amber Suspect card before it, and next, All clear in green once quiet for 10 s; under them the annotated video, framed in red](images/how-it-works.png)

On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).

1. **Train.** YOLOX learns two classes, smoke and fire, from the D-Fire dataset.
2. **Compile.** AI Hub quantizes the model to 8-bit weights and activations (w8a8) and compiles it for the IQ-9075's NPU. The export puts the box decoding inside the graph, so the model outputs boxes, scores and class numbers in the same layout as the YOLOX model in Qualcomm's own IMSDK samples.
3. **Detect.** In IMSDK, the hardware decoder reads the video, `qtimlvconverter` scales each frame to the model's input, `qtimltflite` runs the model on the NPU, and `qtimlpostprocess` filters and de-duplicates the boxes. Python receives each frame's boxes as text metadata.
4. **Decide.** A rule in plain Python counts a detection only if its score clears the class's level (0.35 for both) and at least a quarter of its box lies inside a watched zone. The zone raises an alert when fire has been present in at least 70% of the frames over the last 3 seconds, or smoke over the last 5 seconds. A class seen alone, with the other in under 20% of those frames, must last longer: fire 8 seconds, smoke 10. A short flicker never alerts.
5. **Tell someone.** The alert goes out as an MQTT JSON message, with a snapshot of the frame, and the video gets an overlay showing the zone, the boxes and the timer.

## What you need

| Item | Notes |
|---|---|
| Dragonwing IQ-9075 EVK | Set up with Ubuntu 24.04: https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device |
| A computer with Python 3.11, `uv` and `ffmpeg` | For data preparation, export and the rule replay. Training on it is possible but slow (Step 2) |
| A rented GPU, optional | This guide used a RunPod RTX 4090 through `runpodctl` (https://github.com/runpod/runpodctl), with an API key set by `runpodctl doctor` and the SSH key it creates. Any CUDA machine runs `scripts/cloud/pod_train.sh` |
| Qualcomm AI Hub account | Free (https://aihub.qualcomm.com). After Step 1, save your API token with `.venv/bin/qai-hub configure --api_token YOUR_TOKEN` |
| D-Fire dataset | 21,527 images, about 3 GB. The collection is CC0-1.0, but rights in the images vary (see License) (https://github.com/gaiasd/DFireDataset) |
| IMSDK 2.1 container | Qualcomm's QIM SDK Python image on the board, a 1 GB download, about 4 GB on disk (Step 5) |
| An MQTT broker | `mosquitto` on the board is enough |

## Step 1: get the code and the data

```bash
git clone https://github.com/SamuelAlexander/dragonwing-smoke-fire.git
cd dragonwing-smoke-fire
bash scripts/setup_env.sh   # .venv with PyTorch, YOLOX at a fixed commit, the COCO weights
```

D-Fire's own download link is a SharePoint folder that asks for a sign-in, so this guide uses the Hugging Face mirror of the YOLO-format release (3.1 GB) and checks it against the SHA-256 in `scripts/cloud/pod_train.sh`:

```bash
mkdir -p ~/Datasets/d-fire && cd ~/Datasets/d-fire
curl -L -o dfire.zip https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire/resolve/main/dfire_yolo_20261016.zip
shasum -a 256 dfire.zip   # a128a072a0b17dc538c4c6660053fa37a5c29bbf6aef1c3b93885127adf51663
unzip -q dfire.zip && cd -
```

D-Fire labels are in YOLO format (one text file per image, class 0 is smoke, class 1 is fire). YOLOX and pycocotools read COCO JSON, so convert them once:

```bash
.venv/bin/python scripts/dfire_to_coco.py ~/Datasets/d-fire/dfire_yolo
```

The script prints the counts so you can compare them with D-Fire's README. Ours match: 15,499 training, 1,722 validation and 4,306 test images.

Gotcha: 1,336 files whose names start with `PublicDataset` come from other datasets (HPWREN, FESB and FireNet) with their own terms. We train on them, but never show them and never use them to calibrate the quantizer.

## Step 2: train

```bash
.venv/bin/python scripts/train.py --size s --input 640 --epochs 60 --out runs/s640
```

`train.py` starts from YOLOX's COCO weights and keeps every matching layer, so only the two-class head starts from scratch. It runs on Apple GPUs (MPS) as well as CUDA.

How long it takes decides where to run it. On an M1 Pro, YOLOX-nano at 416 x 416 took 1.86 s per batch of 16 images, plus 0.35 s waiting for data, while other jobs shared the GPU: 36 minutes an epoch. YOLOX-s at 640 is a much bigger job, so by that measure sixty epochs would take days there (an estimate; I did not time it). This run went to one rented RTX 4090:

```bash
scripts/cloud/launch_pod.sh up        # create the GPU pod
scripts/cloud/launch_pod.sh watchdog  # in a second terminal: deletes the pod half an hour before it would cost $8 (set CAP_USD to change)
scripts/cloud/launch_pod.sh start     # copy the scripts, fetch D-Fire on the pod, start training
scripts/cloud/launch_pod.sh status    # repeat until the log shows the test evaluation
scripts/cloud/launch_pod.sh pull      # logs, test result, and best.pth into runs/s640/
scripts/cloud/launch_pod.sh down      # delete the pod; billing stops
```

On the pod, `pod_train.sh` runs `train.py` with `--batch 32 --workers 16 --amp --eval-every 5`, then the test evaluation. Training runs in the background, so `start` returns at once: wait for `status` to show the result before `pull`, or you delete the pod with the weights on it.

An epoch took 1.3 to 2.1 minutes (485 batches of 32). The whole run, dataset download included, kept the pod up for 1.9 hours, at most $1.72 at the secure-cloud rate of $0.89 an hour. The cheaper community GPUs had no free machines that evening.

## Step 3: measure it on the test split

```bash
.venv/bin/python scripts/evaluate.py runs/s640/best.pth --split test
```

On D-Fire's 4,306 test images (`results/train/cloud/`):

| Metric | Value |
|---|---|
| mAP@0.5 | 0.787 |
| mAP@0.5:0.95 | 0.451 |
| AP@0.5, smoke | 0.843 |
| AP@0.5, fire | 0.730 |

Smoke scored higher than fire, which I did not expect from the soft, low-contrast class. The box sizes explain it (`results/train/box_sizes.log`): the median smoke box in the test split covers 14% of its image, the median fire box 0.5%, and 32% of fire boxes are smaller than 32 x 32 pixels against 4% of smoke boxes. Small boxes are where detectors lose AP. Validation sat near 0.75 mAP@0.5 from epoch 20 to 55, then jumped to 0.80 in the last five epochs, which YOLOX trains without mosaic augmentation at the export size.

![A grid of twelve D-Fire test images in four rows: fire and smoke, smoke only, fire only, and nothing labeled, with the model's pink fire and azure smoke boxes over thin gray label outlines](images/dfire-grid.jpg)

*How the trained model sees D-Fire: test images from the D-Fire authors' own cameras, drawn at random (`scripts/render_dfire_grid.py`, fixed seed), one row per kind of label, boxes at 0.35 or more. Most of these fires are small and far away, a puff on a hillside or a flame at night, and it finds them. In the top right image it also calls a city light fire, with a low score, and it draws nothing in the three unlabeled scenes. The dark blur over the hill at the bottom left looks like something close to the lens; D-Fire doesn't label it as smoke either. This is the PyTorch model on the computer, before the 8-bit export.*

## Step 4: compile it for the NPU with AI Hub

```bash
.venv/bin/python scripts/export_aihub.py runs/s640/best.pth --out models/dfire_s640 --check
.venv/bin/python scripts/export_aihub.py runs/s640/best.pth --out models/dfire_s640 --submit
```

Two details make the compiled model drop straight into IMSDK:

- **The outputs.** The export wraps YOLOX so it returns `boxes` (x1, y1, x2, y2 in input pixels), `scores` and `class_idx`, the same three tensors as the YOLOX model in Qualcomm's IMSDK samples. `qtimlpostprocess module=yolov8` accepts that layout, so there is no decoder to write.
- **The colors.** YOLOX trains on BGR images (OpenCV's order); IMSDK feeds RGB. Rather than swap channels for every frame, the export permutes the first convolution's input channels once. `--check` runs both versions on four test images with smoke or fire: the largest box difference is 0.0017 pixels (`results/export_check.log`).

Gotcha: `qtimlvconverter` letterboxes into the top-left corner and pads with black (0), not YOLOX's gray (114). The calibration images for the quantizer are padded the same way.

## Step 5: set up the board

On the board, install Docker and the MQTT broker, and add Qualcomm's device and environment files, which tell Docker what the container may use (NPU, GPU, video codec). They come from an earlier version of Qualcomm's Docker page (https://imsdkdocs.qualcomm.com/archives/2.0.0/advanced/docker); the current page no longer lists the environment file:

```bash
sudo apt update && sudo apt install docker.io qcom-fastrpc1 mosquitto mosquitto-clients python3-venv curl
sudo usermod -aG docker $USER    # log out and in again to apply
sudo mkdir -p /etc/cdi /etc/docker/env
BASE=https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian
sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "$BASE/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "$BASE/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
```

Gotcha: that server limits downloads (HTTP 429). If curl gives up with error 22, wait a few minutes and run the line again.

On your computer, copy the repository and the compiled model to the board (the script expects an SSH alias `iq9075` in `~/.ssh/config`; edit it for your own host):

```bash
bash scripts/sync_board.sh
```

Back on the board, make a Python environment, then pull the container (a 1 GB download, about 4 GB on disk) and start it:

```bash
cd ~/projects/dragonwing-smoke-fire
python3 -m venv venv && venv/bin/pip install ai-edge-litert numpy pillow   # LiteRT for the CPU side of Step 6
docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python@sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e
bash scripts/board/start_container.sh
```

`start_container.sh` starts Qualcomm's container with this folder mounted at `/home/qimsdk/smoke-fire`, the board's MQTT library and any USB camera, and installs Pillow in it. Gotcha: the `latest` tag moves. On 24 December 2026 it points to image 2.2.0, which holds IMSDK 2.1.1, and I have not run this guide on it. The commands here name the exact image I ran, IMSDK 2.1 with Qualcomm's QAIRT runtime 2.50; to try a newer one, set `IMAGE` when you run the script. The versions on the board itself, used for the inference-only times: QAIRT 2.46, Python 3.12.3, ai-edge-litert 2.4.1, mosquitto 2.0.18.

The test media stays out of the repository. On your computer, fetch the Pexels clips and the 20 D-Fire images for Step 6, then copy them over:

```bash
.venv/bin/python scripts/get_clips.py ~/Datasets/smoke-fire-stock
.venv/bin/python scripts/pick_test_images.py --out test-data/npu_vs_cpu
rsync -a ~/Datasets/smoke-fire-stock/h264/ iq9075:projects/dragonwing-smoke-fire/test-data/clips/
bash scripts/sync_board.sh
```

## Step 6: check the NPU against the CPU

A delegate can be fast and wrong, so before trusting the NPU we run the same 20 D-Fire test images through IMSDK on the NPU and through LiteRT on the CPU, feeding both the exact tensor IMSDK produced.

```bash
docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke sh -c "python3 scripts/board/npu_vs_cpu.py imsdk \
  --model models/dfire_s640/dfire_s640_w8a8.tflite --labels models/labels.json \
  --images test-data/npu_vs_cpu/*.jpg --work runs/npu_vs_cpu_s640"
venv/bin/python scripts/board/npu_vs_cpu.py compare --model models/dfire_s640/dfire_s640_w8a8.tflite \
  --labels models/labels.json --work runs/npu_vs_cpu_s640 --out results/npu_vs_cpu
```

The first command runs inside the IMSDK container, the second on the board's own Python with LiteRT. Both keep boxes over 0.30 (`results/npu_vs_cpu/`):

| | Value |
|---|---|
| Images | 20 |
| Boxes on the CPU | 34 |
| Boxes from IMSDK on the NPU | 35 |
| CPU boxes matched on the NPU (same class, overlapping) | 34 of 34 |
| Mean IoU of matched boxes | 0.944 |
| Lowest IoU | 0.556 |
| Largest score difference | 0.095 |

Every CPU box has its twin on the NPU. 13 of the 34 sit in the same place. On 16 an edge moved by one step of the 8-bit output, about 1% of the image height, and on 5 by two to four steps. A step costs a lot of IoU on a small fire box and almost none on a big plume. The one extra NPU box is a fire at 0.359, just over the 0.30 floor, that the CPU presumably scored just under it.

Gotcha: the tensor buffer IMSDK hands to the model can be bigger than the image in it. At 640 x 640 the two match, but at 416 x 416 (the first test model) it was 519,168 bytes of packed image followed by zeros, in a 532,480-byte buffer. Read the first height x width x 3 bytes and ignore the tail.

## Step 7: run the alert app on a video

In a terminal on the board, start watching the messages. The run is short and old messages aren't kept, so do this first:

```bash
mosquitto_sub -h 127.0.0.1 -t 'smokefire/#' -v
```

Then run the app in another terminal on the board:

```bash
docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/smoke_app.py \
  --input test-data/clips/5622766.mp4 --output runs/demo/out.mp4 --events runs/demo \
  --model models/dfire_s640/dfire_s640_w8a8.tflite --mqtt 127.0.0.1
```

Each run writes `events.jsonl` (suspect, alert, clear, dismissed), one JSON file and one snapshot per alert, `frames.jsonl` (every detection on every frame, with the zone's state) and `run.json`. Watch a part of the frame with `--zone NAME x1,y1,x2,y2,...` in frame fractions; repeat it for more zones.

![A burning roof with a smoke box over the sky and a fire box at the end of the ridge, overlay reading Fire alert](images/stills/alert_building_5622766.jpg)

*A true alert: fire along the roof ridge, counted for 3 seconds. The overlay shows the boxes that count, the zone's state and the camera clock.*

![A welder bending over a pipe, with fire boxes on the orange stripes of his vest, overlay reading Fire seen 0.5 s](images/stills/bait-quiet_welding_32243438.jpg)

*A near miss: the model calls the welder's orange vest fire (0.74), not the sparks. The boxes come and go, the fire never fills 70% of its window, and the rule stays quiet.*

![Steam rising from a fenced stone vent in a park, with a smoke box over the steam at 0.84 and the overlay reading Smoke alert](images/stills/false-alert_steam_41024231.jpg)

*A false alert: steam that the model reads as smoke for 10 seconds straight. No timer fixes this one; it needs a zone that leaves out the vent, or steam in the training data as an example of nothing. The Results show the other failures.*

Gotcha: in IMSDK's Python App Builder, every `Pipeline.add()` clears the pipeline's "linked" flag, and an unlinked pipeline is auto-linked in the order elements were added when it starts. Add every element first, then link.

## Step 8: tune the rule on your computer

The board logs every detection, so the rule can be replayed anywhere, in about a second, with other settings:

```bash
python3 scripts/replay.py results/eval/runs/5622766                 # same events as the board
python3 scripts/replay.py results/eval/runs/5622766 --set smoke_s=8 --print
python3 scripts/eval_stock.py score --set min_fraction=0.8
python3 scripts/sweep_rules.py results/eval/runs                 # the rule variants in the Results
```

Runs recorded before the corroboration rule replay without it; add `--set fire_alone_s=8 --set smoke_alone_s=10` to try the shipped rule on them. The app takes the same settings as flags: `--smoke-alone-s 0 --fire-alone-s 0` turns off the longer wait for a class seen alone.

![The flicker test playing at 1.5x speed: autumn leaves with a flash of flame, the overlay, a card naming the rule's current step in its color (suspect in amber, dismissed in green, alert in red, clear in green) and a timeline with a moving playhead over amber and red state bands](images/walkthrough.gif)

*The flicker test (below) as the board logged it, step by step: the card names each event as the rule raises it, and the playhead runs along the timeline below.*

![Timeline of the flicker test in three rows: fire and smoke scores per frame, and the share of frames with fire in the last 3 seconds and smoke in the last 5. Behind them the zone's state as bands over every row: amber Suspect from 8 s, ending Dismissed at 19 s; amber Suspect again from 21 s, then a red Fire alert band from 24 s until All clear at 41 s](images/timeline-flicker.png)

*The flicker test (`results/flicker/`), run under the first rule; the shipped rule replays to the same five events: one second of flame at 8 s fills only a third of the 3-second fire window, so the timer stops and the episode is dismissed at 19 s. Ten seconds of fire from 21 s fill it, and the alert comes 3 seconds in. Built with `scripts/make_flicker_clip.py` from two stock clips.*

## Results

The detector reaches 0.787 mAP@0.5 on D-Fire's test split (smoke 0.843, fire 0.730; Step 3). On the NPU it finds every box the CPU finds on 20 test images, mean IoU 0.944 (Step 6).

On 29 Pexels clips, run on the board with the first rule, fire 3 s and smoke 5 s for either class (`results/eval/`):

| Clips | Count | Alerted | Time to alert |
|---|---|---|---|
| Fire (buildings, wildfire, small flames) | 7 | 7 | 3.0 s on six, 6.2 s on a small flame |
| Smoke (plumes, wildfire, a small fire, a building) | 6 | 6 | 5.0 s (the building clip alerted on fire at 3.0 s) |
| Bait (steam, fog, dust, clouds, sunsets, a lava lamp, autumn leaves, headlights, a traffic light, red clothing) | 15 | 5 | |
| Welding sparks | 1 | 0 | |

All 13 fire and smoke clips raised an alert. Five of the 16 others did too: two steam clips, fog over fields, dust in a warehouse (all as smoke) and a flashing orange traffic light (as fire, after 10.5 s).

![Four stock clips as the board saw them, each a few seconds before and after its alert: a house fire, a forest fire at night, a burning building from a drone and a grass fire, with the overlay turning red](images/catches.gif)

*Fires the board caught: its logged detections, replayed through the shipped rule (next section). Each clip runs from a few seconds before the alert to just after it. Fire with smoke beside it alerts after 3 s.*

### Cutting the false alerts

Each of those five was one class alone: smoke and no fire, or fire and no smoke. Most of the real fires show both. So I made a class seen alone wait longer, and replayed the board's logged detections through each variant (`results/eval/rule_sweep.log`):

| Rule | Fire and smoke clips alerted | False alerts on bait | Time to alert, median and slowest |
|---|---|---|---|
| Fire 3 s, smoke 5 s (the first rule) | 13 of 13 | 5 of 16 | 3.0 s, 6.2 s |
| Smoke 8 s | 12 of 13 | 4 of 16 | 3.0 s, 8.0 s |
| 85% of frames instead of 70% | 13 of 13 | 4 of 16 | 3.0 s, 24.2 s |
| Fire alone 8 s | 13 of 13 | 4 of 16 | 3.0 s, 6.2 s |
| Fire alone 8 s, smoke alone 10 s | 12 of 13 | 2 of 16 | 3.0 s, 10.0 s |

The last row is the rule this guide ships and the app's default. It removes three of the five false alerts: dust, fog and the traffic light. The price is time on smoke with no fire: three smoke clips now alert at 10 s instead of 5, and one small smoke clip, only 6 seconds long, ends before its 10-second window can fill. Fire with smoke beside it still alerts at 3 s. A board run of four clips with the new defaults gave the same events as the replay (`results/eval/new_rule_board/`).

Two caveats on that row. I picked the 8 and 10 seconds on these 29 clips, so 2 of 16 says how well the rule fits them; a fresh set of clips would test it. And a fire that starts as smoke alone, a smoldering one, now waits 10 seconds for its alert. Which way to set it depends on the site. Where steam is common, in a kitchen or a laundry, keep the default. Where a slow smolder matters most, in an archive or a server room, run the app with `--smoke-alone-s 0` and accept more false alerts.

![Steam, fog, dust and a flashing traffic light as the board saw them: the model draws smoke or fire boxes on each, the steam still raises an alert and the other three stay quiet](images/fools.gif)

*What fools the model: the board's logged detections, replayed through the shipped rule. It reads steam, fog and dust as smoke and the traffic light as fire. Only the steam still alerts.*

![Six frames from the board's log under the shipped rule: two steam clips still raise a smoke alert at 10 s, a small smoke clip ends before its window fills, and dust, fog and a flashing orange traffic light are detected but never alert](images/false-alerts.png)

*The five first-rule false alerts and the clip the new rule misses, as the shipped rule decides them. Red: still a false alert. Amber: a real smoke clip, now missed. Green: now quiet, though the model still scores the dust and fog as smoke (0.93 and 0.81) and the traffic light as fire (0.74). Steam is what remains, and no timer fixes it: it needs a zone that leaves out the vent, or steam in the training data.*

The fire and smoke clips are outdoor and mostly large fires. None shows a fire indoors or in a factory, so these numbers say little about the hall this guide opened with. Two more caveats: D-Fire includes images from the web, so a frame of a stock clip could be close to a training image, and the 29 clips are few. The first rule's settings (3 s, 5 s, 70%) were set before the board run and not tuned on these clips.

### Speed on the board

Board speed, measured on the IQ-9075 with the CPU governor pinned to `performance` (`results/bench/`), for the trained YOLOX-s at 640 x 640, w8a8. Inference is the mean of 50 runs on random input after 5 warm-up runs:

| What | Backend | Time |
|---|---|---|
| Inference only | NPU, default performance mode | 5.59 ms |
| Inference only | NPU, `htp_performance_mode=1` | 3.29 ms |
| Inference only | CPU, 8 threads (XNNPACK) | 35.32 ms |
| End to end, 1080p file to annotated 1080p file, Python overlay | NPU, default performance mode | 100 FPS |
| End to end, same, IMSDK's native overlay | NPU, default performance mode | 159 FPS |

End to end covers hardware decode, scaling, inference, post-processing, the rule in Python, the overlay and hardware encode, unthrottled, on a 40-second fire clip. The Python overlay draws every box, 7.5 per frame on this clip. The drawing takes about 7 ms a frame, partly overlapped with the other stages. Either way there is room for more than a single 30 FPS camera.

## Project structure

```text
dragonwing-smoke-fire/
├── scripts/
│   ├── dfire_to_coco.py        D-Fire YOLO labels to COCO JSON, with counts
│   ├── train.py                fine-tune YOLOX on MPS, CUDA or CPU
│   ├── evaluate.py             mAP on a split (pycocotools)
│   ├── export_aihub.py         RGB export, w8a8 quantize and compile with AI Hub
│   ├── cloud/                  launch_pod.sh (from your computer) and pod_train.sh (on the GPU)
│   ├── board/                  start_container.sh, npu_vs_cpu.py, bench.py
│   ├── smoke_app.py            the IMSDK pipeline, rule, overlay, snapshots and MQTT
│   ├── fire_rules.py           zones and persistence, plain Python (tests in scripts/tests/)
│   ├── replay.py               rebuild a run's events from its frames.jsonl
│   ├── eval_stock.py           run and score the stock clips
│   ├── sweep_rules.py          re-score the stock clips under rule variants
│   ├── get_clips.py            fetch and re-encode the Pexels clips
│   ├── make_flicker_clip.py    the flicker test clip
│   └── render_*, overlay.py   the pictures in this README (they need my brand files, not included)
├── models/labels.json          class names for qtimlpostprocess
├── test-data/                  stock clip list, SOURCES.md, the 20 NPU-vs-CPU images (fetched)
├── results/                    every number in this guide, with the command that made it
├── images/                     the pictures above
└── verify                      unit tests, replay of every run, prose, claims and brand checks
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Failed to link static elements at index 13 and 14` | An element was added after the last `link()` call. Add everything, then link |
| No messages on `mosquitto_sub` | Start the app with `--mqtt HOST` and subscribe to `smokefire/#`. While it runs, it sends a status for every second of video to `smokefire/cam-01/status` and each event (suspect, alert, clear, dismissed) to `smokefire/cam-01/events`, so silence means it is not connected |
| `No module named 'PIL'` in the container | `start_container.sh` installs Pillow; run it again, or `pip install --break-system-packages pillow` |
| Boxes shifted or colors wrong on the NPU | Run the export with `--check` to confirm the RGB graph matches the training model, and check the calibration padding is 0 |

## Going further

- **Teach it what steam is.** Both false alerts left are steam, and the model still scores dust and fog as smoke. Add frames of them to training as images with no boxes, and they become examples of "not smoke".
- **Draw the zones.** A zone around the machines, not the windows, the sky or the vents, removes most of what fooled the model here. `--zone` takes any polygon in frame fractions.
- **A live camera.** `smoke_app.py` reads files only. A USB webcam through `v4l2src` is the likely next step, and I have not tried it here. Qualcomm's Docker page says its own camera path is not supported in the container.
- **A model for your own site.** The same steps train any YOLOX detector on your own labels and run it in IMSDK with no decoder to write.

## Credits

- D-Fire dataset by Gaia, solutions on demand: https://github.com/gaiasd/DFireDataset. Its authors ask for this citation: P. V. A. B. de Venâncio, A. C. Lisboa and A. V. Barbosa, "An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices", Neural Computing and Applications, 2022
- The `PublicDataset` images inside D-Fire: HPWREN (UC San Diego), the Center for Wildfire Research at FESB (University of Split) and FireNet (A. Jadon and others, 2019)
- The YOLO-format copy of D-Fire used here: https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire
- YOLOX and its COCO-pretrained weights, Megvii: https://github.com/Megvii-BaseDetection/YOLOX
- The export wrapper, adapted from Qualcomm AI Hub Models: https://github.com/qualcomm/ai-hub-models
- Test clips from Pexels, one line per creator in `test-data/SOURCES.md`
- The IQ-9075 EVK photo in the diagram is Qualcomm's product image, cut out and toned down: https://www.qualcomm.com/developer/hardware/qualcomm-iq-9075-evaluation-kit-evk
- Montserrat font by the Montserrat Project Authors

## License

The code in this repository is Apache-2.0. Everything else keeps its own license:

- **D-Fire:** CC0-1.0. Its LICENSE says the authors hold no copyright over the images themselves, and more than half of them were collected from the web and public datasets. The D-Fire grid in Step 3 shows only files from the authors' own cameras.
- **`PublicDataset` images:** their original providers' terms.
- **YOLOX code and pretrained weights:** Apache-2.0.
- **The export wrapper in `scripts/export_aihub.py`:** BSD-3-Clause, in `LICENSES/`.
- **Test clips:** Pexels License. They are not in this repository; `scripts/get_clips.py` downloads them.
- **IQ-9075 EVK photo:** Qualcomm's, not covered by this repository's license.
- **Montserrat:** OFL-1.1, in `assets/fonts/OFL.txt`.

**Trained weights are not included.** Weights you train learn from the web and `PublicDataset` images too, so check those terms before you ship a model. Step 2 trains your own.
