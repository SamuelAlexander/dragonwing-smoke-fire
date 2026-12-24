"""Download the Pexels clips in test-data/stock/clips.csv and make board-ready copies.

    python scripts/get_clips.py ~/Datasets/smoke-fire-stock

For each clip: follows Pexels' download link, prefers the 1920x1080 file over 4K,
saves <out>/raw/<id>.mp4, then writes <out>/h264/<id>.mp4: trimmed to the CSV's
start/dur, 1920 px wide at most, H.264 High, yuv420p, BT.709 tags, no audio (what the
board's v4l2h264dec accepts). Clips stay out of the repo (Pexels license).
"""
import csv
import os
import re
import subprocess
import sys

# the arm64 build: an x86_64 ffmpeg under Rosetta can hang on Apple Silicon
FFMPEG = os.environ.get("FFMPEG") or next((p for p in ("/opt/homebrew/bin/ffmpeg",) if os.path.exists(p)), "ffmpeg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve(clip_id):
    r = subprocess.run(["curl", "-sIL", f"https://www.pexels.com/download/video/{clip_id}/"],
                       capture_output=True, text=True)
    locs = re.findall(r"(?im)^location:\s*(\S+)", r.stdout)
    if not locs:
        return None
    url = locs[-1]
    m = re.search(r"-(uhd|hd)_(\d+)_(\d+)_(\d+)fps\.mp4", url)
    if m and m.group(1) == "uhd":
        w, h = int(m.group(2)), int(m.group(3))
        hw, hh = (1920, 1080) if w >= h else (1080, 1920)
        alt = url.replace(m.group(0), f"-hd_{hw}_{hh}_{m.group(4)}fps.mp4")
        ok = subprocess.run(["curl", "-sfI", alt], capture_output=True).returncode == 0
        if ok:
            return alt
    return url


def main():
    out = os.path.expanduser(sys.argv[1])
    os.makedirs(f"{out}/raw", exist_ok=True)
    os.makedirs(f"{out}/h264", exist_ok=True)
    with open(os.path.join(ROOT, "test-data/stock/clips.csv"), newline="") as f:
        clips = list(csv.DictReader(f))
    for c in clips:
        raw, dst = f"{out}/raw/{c['id']}.mp4", f"{out}/h264/{c['id']}.mp4"
        if not os.path.exists(raw):
            url = resolve(c["id"])
            if not url or subprocess.run(["curl", "-sSLf", "-o", raw + ".part", url]).returncode:
                print(f"FAIL download {c['id']}", file=sys.stderr)
                continue
            os.replace(raw + ".part", raw)
            print(f"got  {c['id']} {os.path.getsize(raw) / 1e6:.0f} MB {os.path.basename(url)}", flush=True)
        if not os.path.exists(dst):
            cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-ss", c["start"], "-t", c["dur"], "-i", raw,
                   "-an", "-vf", "scale='min(1920,iw)':-2,format=yuv420p,"
                   "setparams=color_trc=bt709:color_primaries=bt709:colorspace=bt709",
                   "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "20",
                   "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
                   "-movflags", "+faststart", dst]
            if subprocess.run(cmd).returncode:
                print(f"FAIL encode {c['id']}", file=sys.stderr)
                continue
            print(f"h264 {c['id']} {c['kind']} {c['category']}", flush=True)


if __name__ == "__main__":
    main()
