#!/bin/bash
# Mirror the Mac copy (the source of truth) to the board: ~/projects/dragonwing-smoke-fire.
# Files the container wrote are root-owned; hand them back first so rsync can update them.
set -eu
cd "$(dirname "$0")/.."
ssh iq9075 'mkdir -p projects; docker exec qimsdk-smoke chown -R 1000:1000 /home/qimsdk/smoke-fire 2>/dev/null || true'
rsync -a --exclude __pycache__ --exclude .venv --exclude vendor --exclude runs --exclude .git \
  --exclude media --exclude 'test-data/clips' ./ iq9075:projects/dragonwing-smoke-fire/
