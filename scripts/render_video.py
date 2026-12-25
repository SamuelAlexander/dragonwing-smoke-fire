"""Assemble the guide's videos from the reels (render_reel.py), the hero (render_hero.py) and
brand cards. Captions only, no voice: every word is on screen. Silent audio track so every
platform accepts the file. Every number on a card is in the README's Results.

  launch  about a minute: three catches, how it decides (the hero), three fools, numbers, outro
  short   42 s: four catches, four fools, outro
Docs clips (30 s or less, one idea each) are cut from the reels by render_docs_gifs.sh.

Every part is rendered in the shape asked for (16x9 for YouTube; 4x3, 4x5 and 9x16 for the
README, feeds and Reels), so nothing is letterboxed; 9x16 cards keep to the safe zone.
Brand v4: cards on the lap ground (tall for the portrait shapes), Montserrat through typo, one
key word of each title in copper and the NPU's number in copper. The numbers on the numbers
card come from results/claims.tsv (each row checked against its source by check-claims).

    .venv/bin/python scripts/render_video.py launch --shape 16x9 -o media/smoke-fire-launch-16x9.mp4
    .venv/bin/python scripts/render_video.py short --shape 9x16 -o media/smoke-fire-short-9x16.mp4
    .venv/bin/python scripts/render_video.py launch --shape 9x16 --preview -o media/cards   # card PNGs only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brand_tokens as T  # noqa: E402
import typo  # noqa: E402
from render_reel import FFMPEG, FPS, Writer  # noqa: E402

ROOT = os.path.dirname(HERE)
MEDIA = os.path.join(ROOT, "media")
REPO = "github.com/SamuelAlexander/dragonwing-smoke-fire"

SEED = 4                                   # the project's ground seed (media/brand.json)


def claim(cid):
    """A number as the README states it: its row in results/claims.tsv."""
    with open(os.path.join(ROOT, "results", "claims.tsv")) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] == cid:
                return p[1]
    raise KeyError(cid)


def numbers():
    return [(claim("map50"), "mAP@0.5 on D-Fire's test images, before the 8-bit export", False),
            (claim("npu_ms"), f"inference on the IQ-9075's NPU; {claim('cpu_ms')} on 8 CPU threads", True),
            (claim("e2e_hud"), "end to end: 1080p file in, annotated file out", False),
            (claim("fa_2"), "bait clips still alert (rule tuned on these clips)", False)]


# Canvas and the area every card's text stays in (9:16: the Reels/Shorts safe zone).
SHAPES = {"16x9": (1920, 1080, (120, 0, 1800, 1080)), "4x3": (1440, 1080, (100, 0, 1340, 1080)),
          "4x5": (1080, 1350, (60, 0, 1020, 1350)), "9x16": (1080, 1920, (60, 220, 940, 1480))}


def fit(text, weight, size, width):
    while typo.width(text, weight, size) > width and size > 18:
        size -= 2
    return size


def wrap(text, weight, size, width, least=30):
    """Lines and size: one line if it fits at `least` px or more, else two lines at `size`
    (shrunk only if a half is still too wide)."""
    f = fit(text, weight, size, width)
    if f >= least:
        return [text], f
    words = text.split()
    best = min(range(1, len(words)), key=lambda k: max(typo.width(" ".join(words[:k]), weight, size),
                                                       typo.width(" ".join(words[k:]), weight, size)))
    lines = [" ".join(words[:best]), " ".join(words[best:])]
    return lines, fit(max(lines, key=len), weight, size, width)


def text_lines(d, xy, text, weight, size, width, fill, least=30):
    """Draw `text` wrapped by wrap(), cap tops at y; returns the y below it."""
    lines, f = wrap(text, weight, size, width, least)
    x, y = xy
    for ln in lines:
        typo.put(d, (x, y), ln, weight, f, fill=fill, anchor="lc")
        y += int(f * 1.25)
    return y


def key_spans(line, key):
    i = line.find(key) if key else -1
    return [(i, i + len(key), T.ACCENT)] if i >= 0 else ()


def card(shape, kind, title="", sub="", key=None):
    w, h, (x0, y0, x1, y1) = SHAPES[shape]
    img = T.ground((w, h), "tall" if h > w else "lap", seed=SEED)
    d = ImageDraw.Draw(img)
    cw, cy = x1 - x0, (y0 + y1) // 2
    big = 96 if cw > 1100 else 80
    if kind == "section":
        lines = [title] if typo.width(title, "ExtraBold", big) <= cw else title.rsplit(" ", 1)
        ty = cy - 30 - (len(lines) - 1) * big // 2
        for k, ln in enumerate(lines):
            typo.put(d, ((x0 + x1) // 2, ty + k * int(big * 1.1)), ln, "ExtraBold", big, anchor="mm",
                     spans=key_spans(ln, key))
        if sub:
            typo.put(d, ((x0 + x1) // 2, ty + (len(lines) - 1) * int(big * 1.1) + 90), sub, "SemiBold",
                     fit(sub, "SemiBold", 40, cw), fill=T.TEXT_2, anchor="mm")
    elif kind == "numbers":
        step = 180 if h <= 1080 else 230
        top = cy - (110 + 4 * step) // 2
        typo.put(d, (x0, top), "What I measured", "ExtraBold", fit("What I measured", "ExtraBold", 72, cw), anchor="lc")
        for k, (n, line, lead) in enumerate(numbers()):
            y = top + 150 + k * step
            typo.put(d, (x0, y), n, "ExtraBold", 72, fill=T.ACCENT if lead else T.TEXT, anchor="lc")
            text_lines(d, (x0, y + 86), line, "SemiBold", 34, cw, T.TEXT_2)
    elif kind == "outro":
        name = "Smoke and fire early warning"
        lines = [name] if typo.width(name, "ExtraBold", 80) <= cw else ["Smoke and fire", "early warning"]
        y = cy - 260 - (len(lines) - 1) * 50
        for ln in lines:
            typo.put(d, (x0, y), ln, "ExtraBold", 80, anchor="lc", spans=key_spans(ln, "early warning"))
            y += 100
        sub = "YOLOX in Qualcomm IMSDK, on the NPU"
        y = text_lines(d, (x0, y + 20), sub, "SemiBold", 40, cw, T.TEXT_2) + 40
        typo.put(d, (x0, y + 2), "Not a certified smoke detector.", "Bold",
                 fit("Not a certified smoke detector.", "Bold", 40, cw), anchor="lc")
        typo.put(d, (x0, y + 60), "Use it alongside a certified detector.", "SemiBold",
                 fit("Use it alongside a certified detector.", "SemiBold", 34, cw), fill=T.TEXT_2, anchor="lc")
        y += 170
        rl = [REPO] if typo.width(REPO, "Bold", 40) <= cw else ["github.com/SamuelAlexander/", "dragonwing-smoke-fire"]
        for ln in rl:
            typo.put(d, (x0, y), ln, "Bold", 38 if len(rl) > 1 else 40, anchor="lc")
            y += 50
        foot = "Clips: Pexels. Boxes and alerts: the board's own logs."
        lines, f = wrap(foot, "SemiBold", 28, cw, least=26)
        fy = (y1 if y1 < h else h - 60) - len(lines) * 36
        for ln in lines:
            typo.put(d, (x0, fy), ln, "SemiBold", f, fill=T.TEXT_2, anchor="lc")
            fy += 36
    if shape == "9x16":
        T.mark_at(img, 940, 1478)
    else:
        T.mark_at(img, x1, h - round(0.067 * h))
    return np.asarray(img)[:, :, ::-1].copy()


def still_clip(img, secs, path):
    w = Writer(path, img.shape[1], img.shape[0])
    n = int(secs * FPS)
    ink = np.array(T.INK[::-1], np.float32)
    for k in range(n):                                   # fade in from ink over 0.3 s
        f = min(1.0, k / (0.3 * FPS))
        w.put((img.astype(np.float32) * f + ink * (1 - f)).astype(np.uint8))
    w.close()
    return path


def join(parts, out, w, h):
    """parts: (path, start, length or None). Scales and pads each to w x h, then concatenates."""
    args, chains = [FFMPEG, "-loglevel", "error", "-y", "-threads", "4"], []
    for k, (p, ss, t) in enumerate(parts):
        args += ["-ss", str(ss)] + (["-t", str(t)] if t else []) + ["-i", p]
        chains.append(f"[{k}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                      f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x0D1715,fps={FPS},setsar=1,format=yuv420p[v{k}]")
    n = len(parts)
    args += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    fc = ";".join(chains) + ";" + "".join(f"[v{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    args += ["-filter_complex", fc, "-map", "[v]", "-map", f"{n}:a", "-shortest", "-c:v", "libx264", "-crf", "20",
             "-preset", "medium", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", out]
    subprocess.run(args, check=True)
    dur = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
    print(out, f"{float(dur):.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["launch", "short"])
    ap.add_argument("--shape", choices=list(SHAPES), required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--preview", action="store_true", help="write the cards as PNGs to --out (a folder)")
    a = ap.parse_args()
    sh = a.shape
    W, H, _ = SHAPES[sh]
    m = lambda f: os.path.join(MEDIA, f)
    cards = {"outro": card(sh, "outro")}
    if a.kind == "launch":
        cards.update(decides=card(sh, "section", "How it decides", "Detections, a timer, then an alert", "decides"),
                     fools=card(sh, "section", "What fools it", "Bait clips, and what the rule did", "fools"),
                     numbers=card(sh, "numbers"))
    if a.preview:
        os.makedirs(a.out, exist_ok=True)
        for k, img in cards.items():
            Image.fromarray(img[:, :, ::-1]).save(os.path.join(a.out, f"{a.kind}-{sh}-{k}.png"))
            print(os.path.join(a.out, f"{a.kind}-{sh}-{k}.png"))
        return
    hero = os.path.join(ROOT, "images", "hero.mp4") if sh == "4x3" else m(f"hero-{sh}.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        c = {k: still_clip(img, {"numbers": 7.0, "outro": 6.0}.get(k, 2.0), os.path.join(tmp, f"{k}.mp4"))
             for k, img in cards.items()}
        if a.kind == "launch":                  # three of each reel, 4.5 s apiece; 10 s of the hero
            parts = [(m(f"reel-catches-{sh}.mp4"), 0, 13.5), (c["decides"], 0, None), (hero, 0, 10.0),
                     (c["fools"], 0, None), (m(f"reel-fools-{sh}.mp4"), 0, 13.5), (c["numbers"], 0, None),
                     (c["outro"], 0, None)]
        else:                                   # first four of each reel, 4.5 s apiece
            parts = [(m(f"reel-catches-{sh}.mp4"), 0, 18.0), (m(f"reel-fools-{sh}.mp4"), 0, 18.0),
                     (c["outro"], 0, None)]
        join(parts, a.out, W, H)


if __name__ == "__main__":
    main()
