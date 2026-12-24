"""Build the flicker test clip for the alert rule from two stock clips.

    python scripts/make_flicker_clip.py ~/Datasets/smoke-fire-stock --calm 5382693 \
        --fire 7533265 --fire-at 2 --out ~/Datasets/smoke-fire-stock/h264/flicker_test.mp4

Timeline (seconds): calm 0-8, fire 8-9 (a 1 s flicker), calm 9-21, fire 21-31 (10 s),
calm 31-43. The rule should log suspect then dismissed for the flicker, and one
alert for the 10 s run. The segment table goes to <out>.json for the eval script.
"""
import argparse
import json
import os
import subprocess

# the arm64 build: an x86_64 ffmpeg under Rosetta can hang on Apple Silicon
FFMPEG = os.environ.get("FFMPEG") or next((p for p in ("/opt/homebrew/bin/ffmpeg",) if os.path.exists(p)), "ffmpeg")

SEGMENTS = [("calm", 8), ("fire", 1), ("calm", 12), ("fire", 10), ("calm", 12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stock")
    ap.add_argument("--calm", required=True, help="clip id of the scene with no smoke or fire")
    ap.add_argument("--fire", required=True, help="clip id with fire in view throughout")
    ap.add_argument("--fire-at", type=float, default=0.0, help="start offset in the fire clip")
    ap.add_argument("--calm-at", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = {"calm": os.path.join(os.path.expanduser(a.stock), "h264", f"{a.calm}.mp4"),
           "fire": os.path.join(os.path.expanduser(a.stock), "h264", f"{a.fire}.mp4")}
    pos = {"calm": a.calm_at, "fire": a.fire_at}
    length = {k: float(subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries",
                                       "format=duration", "-of", "csv=p=0", v],
                                      capture_output=True, text=True, check=True).stdout) for k, v in src.items()}
    inputs, filters, table, t = [], [], [], 0.0
    for i, (kind, dur) in enumerate(SEGMENTS):
        if pos[kind] + dur > length[kind]:   # source too short: start it again from the top
            pos[kind] = 0.0
        inputs += ["-ss", str(pos[kind]), "-t", str(dur), "-i", src[kind]]
        filters.append(f"[{i}:v]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
                       f"fps=30,setsar=1,format=yuv420p[v{i}]")
        table.append({"kind": kind, "start": t, "end": t + dur, "clip": a.calm if kind == "calm" else a.fire,
                      "clip_start": pos[kind]})
        pos[kind] += dur
        t += dur
    fc = ";".join(filters) + ";" + "".join(f"[v{i}]" for i in range(len(SEGMENTS))) + \
        f"concat=n={len(SEGMENTS)}:v=1:a=0[out]"
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", *inputs, "-filter_complex", fc, "-map", "[out]",
                    "-c:v", "libx264", "-profile:v", "high", "-crf", "20", "-x264-params",
                    "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
                    "-movflags", "+faststart", a.out], check=True)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump({"calm": a.calm, "fire": a.fire, "segments": table}, f, indent=1)
    print(a.out, f"{t:.0f} s")


if __name__ == "__main__":
    main()
