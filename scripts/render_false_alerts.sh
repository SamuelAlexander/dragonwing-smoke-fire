#!/bin/sh
# The README's failure figure: the stock clips that raised a false alert under the first
# rule (fire 3 s, smoke 5 s) and the clip the corroboration rule costs, as the rule now
# decides them. Stills come from render_stills.py with the shipped rule:
#   .venv/bin/python scripts/render_stills.py --clips ~/Datasets/smoke-fire-stock/h264 \
#       --out images/stills --set fire_alone_s=8 --set smoke_alone_s=10
# Numbers in the captions: results/eval/rule_sweep.log and results/eval/score_corroborated.md.
# The tiles are rendered here without the corner mark: the sheet carries one mark.
cd "$(dirname "$0")/.." || exit 1
S=$(mktemp -d)
.venv/bin/python scripts/render_stills.py --clips ~/Datasets/smoke-fire-stock/h264 --out "$S" --no-mark \
    --set fire_alone_s=8 --set smoke_alone_s=10 --only 41024231 6527496 34576404 31794185 34663220 4208220 >/dev/null
.venv/bin/python scripts/render_sheet.py --cols 3 -o images/false-alerts.png \
 --tile "$S/false-alert_steam_41024231.jpg|Steam vent: still alerts|Smoke alone: alert at 10.0 s, was 5.0 s|alert" \
 --tile "$S/false-alert_steam_6527496.jpg|Steam on a night street: still alerts|Smoke alone: alert at 10.0 s, was 5.0 s|alert" \
 --tile "$S/near-miss_small_34576404.jpg|Small smoke: now missed|Smoke 0.93 alone; the clip ends at 6 s|missed" \
 --tile "$S/bait-quiet_dust_31794185.jpg|Dust: now quiet|Smoke 0.93 alone, no alert; was 6.8 s|quiet" \
 --tile "$S/bait-quiet_fog_34663220.jpg|Fog: now quiet|Smoke 0.81 alone, no alert; was 5.0 s|quiet" \
 --tile "$S/bait-quiet_lights_4208220.jpg|Traffic light: now quiet|Fire 0.74 alone, no alert; was 10.5 s|quiet"
