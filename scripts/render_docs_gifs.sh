#!/bin/sh
# The README's docs clips: one idea each, 30 s or less, as GIFs in the section they belong to.
# Cut from the 4:3 reels (render_reel.py --shape 4x3); the hero GIF is made from images/hero.mp4:
#   .venv/bin/python scripts/make_gif.py images/hero.mp4 images/hero.gif --t 6 --fps 8 --width 600 --dither bayer:bayer_scale=4
#   walkthrough.gif  the flicker test, played at 1.5x (Step 8)
#   catches.gif      the first four catches, 18 s (Results)
#   fools.gif        steam, fog, dust and the traffic light, 18 s (Cutting the false alerts)
# make_gif.py keeps the brand's state colors in each GIF's palette.
# The mp4 cuts go to media/docs/ for sites that take video.
cd "$(dirname "$0")/.." || exit 1
FF=${FFMPEG:-/opt/homebrew/bin/ffmpeg}
PY=.venv/bin/python
mkdir -p media/docs
for spec in walkthrough:28.7 catches:18 fools:18; do
    k=${spec%%:*}; t=${spec##*:}
    $FF -loglevel error -y -t "$t" -i "media/reel-$k-4x3.mp4" -c copy "media/docs/$k-4x3.mp4"
    FFMPEG=$FF $PY scripts/make_gif.py "media/reel-$k-4x3.mp4" "images/$k.gif" --t "$t" --fps 6 --width 560 || exit 1
done
