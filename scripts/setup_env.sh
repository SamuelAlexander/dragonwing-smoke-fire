#!/bin/bash
# Mac-side environment: training (PyTorch on MPS), evaluation and AI Hub compile.
# Creates .venv (arm64 Python 3.11 via uv) and clones YOLOX into vendor/YOLOX at a fixed commit.
set -eu
cd "$(dirname "$0")/.."
YOLOX_COMMIT=6ddff4824372906469a7fae2dc3206c7aa4bbaee
if [ ! -d vendor/YOLOX ]; then
  git clone -q https://github.com/Megvii-BaseDetection/YOLOX vendor/YOLOX
fi
git -C vendor/YOLOX checkout -q "$YOLOX_COMMIT"
# MPS: YOLOX passes CUDA tensor-type strings to .type(); use .to(tensor) instead
git -C vendor/YOLOX apply --check ../../scripts/yolox_mps.patch 2>/dev/null && git -C vendor/YOLOX apply ../../scripts/yolox_mps.patch
uv venv -q --python 3.11 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
# COCO-pretrained YOLOX checkpoints (Apache-2.0), the starting point for fine-tuning
mkdir -p ~/Datasets/yolox-weights
for m in nano tiny s; do
  f=~/Datasets/yolox-weights/yolox_$m.pth
  [ -f "$f" ] || curl -sL -o "$f" "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_$m.pth"
done
echo "ready: source .venv/bin/activate"
