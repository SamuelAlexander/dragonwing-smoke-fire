"""Pick a fixed, seeded set of D-Fire test images for the NPU-vs-CPU box check.

Stratified: 8 with fire and smoke, 4 fire only, 4 smoke only, 4 with neither.
`PublicDataset*` files are skipped (third-party terms). Copies them to --out.

    python scripts/pick_test_images.py --out test-data/npu_vs_cpu
"""
import argparse
import os
import random
import shutil
from pathlib import Path

ROOT = Path(os.path.expanduser("~/Datasets/d-fire/dfire_yolo/test"))


def classes(stem):
    p = ROOT / "labels" / f"{stem}.txt"
    lines = p.read_text().split("\n") if p.exists() else []
    return {int(line.split()[0]) for line in lines if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    groups = {"both": [], "fire": [], "smoke": [], "none": []}
    for f in sorted((ROOT / "images").glob("*.jpg")):
        if f.name.startswith("PublicDataset"):
            continue
        c = classes(f.stem)
        key = "both" if c == {0, 1} else "fire" if c == {1} else "smoke" if c == {0} else "none"
        groups[key].append(f)
    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for key, n in (("both", 8), ("fire", 4), ("smoke", 4), ("none", 4)):
        for f in rng.sample(groups[key], n):
            shutil.copy(f, a.out / f.name)
            print(key, f.name)


if __name__ == "__main__":
    main()
