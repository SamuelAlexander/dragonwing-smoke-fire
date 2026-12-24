#!/bin/bash
# Train YOLOX on D-Fire on a rented CUDA GPU (tested target: a RunPod PyTorch pod, RTX 4090).
# Copy this repo's scripts/ to the pod (scripts/cloud/launch_pod.sh does it from a Mac), then
# run from the repo root:
#     bash scripts/cloud/pod_train.sh s 640 60
# Fetches D-Fire (Hugging Face mirror, SHA-256 checked) and the COCO checkpoint, then trains
# with mixed precision. Checkpoints and logs land in runs/<size><input>/.
set -euo pipefail
SIZE=${1:-s}; INPUT=${2:-640}; EPOCHS=${3:-60}; BATCH=${BATCH:-32}; WORKERS=${WORKERS:-$(( $(nproc) < 16 ? $(nproc) : 16 ))}
cd "$(dirname "$0")/../.."
DATA=${DATA:-$HOME/Datasets/d-fire}
ZIP_SHA=a128a072a0b17dc538c4c6660053fa37a5c29bbf6aef1c3b93885127adf51663

python -m pip install -q --break-system-packages loguru tabulate pycocotools thop psutil tqdm opencv-python-headless pillow
if [ ! -d vendor/YOLOX ]; then
  git clone -q https://github.com/Megvii-BaseDetection/YOLOX vendor/YOLOX
  git -C vendor/YOLOX checkout -q 6ddff4824372906469a7fae2dc3206c7aa4bbaee
  git -C vendor/YOLOX apply "$PWD/scripts/yolox_mps.patch"
fi
mkdir -p "$DATA" ~/Datasets/yolox-weights
if [ ! -f "$DATA/dfire_yolo/annotations/test.json" ]; then
  curl -sL -o "$DATA/dfire.zip" \
    https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire/resolve/main/dfire_yolo_20261016.zip
  echo "$ZIP_SHA  $DATA/dfire.zip" | sha256sum -c -
  (cd "$DATA" && python -m zipfile -e dfire.zip . && rm dfire.zip)
  python scripts/dfire_to_coco.py "$DATA/dfire_yolo"
fi
W=~/Datasets/yolox-weights/yolox_$SIZE.pth
[ -f "$W" ] || curl -sL -o "$W" \
  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_$SIZE.pth"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=runs/${SIZE}${INPUT}
python scripts/train.py --size "$SIZE" --input "$INPUT" --epochs "$EPOCHS" --batch "$BATCH" \
  --workers "$WORKERS" --amp --eval-every 5 --data-dir "$DATA/dfire_yolo" --out "$OUT" --resume
python scripts/evaluate.py "$OUT/best.pth" --split test --data-dir "$DATA/dfire_yolo"
