"""Box sizes per class in a D-Fire split: why fire scores lower AP than smoke.

    python scripts/box_sizes.py --split test > results/train/box_sizes.log
"""
import argparse
import json
import os
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--data-dir", default=os.path.expanduser("~/Datasets/d-fire/dfire_yolo"))
args = ap.parse_args()
d = json.load(open(os.path.join(args.data_dir, "annotations", f"{args.split}.json")))
imgs = {i["id"]: i for i in d["images"]}
print(f"command: python scripts/box_sizes.py --split {args.split}")
for c in d["categories"]:
    anns = [a for a in d["annotations"] if a["category_id"] == c["id"]]
    rel = [a["area"] / (imgs[a["image_id"]]["width"] * imgs[a["image_id"]]["height"]) for a in anns]
    small = sum(a["area"] < 32 * 32 for a in anns)
    print(f"{c['name']}: {len(anns)} boxes, median box {100 * st.median(rel):.2f}% of the image, "
          f"{small} ({100 * small / len(anns):.0f}%) smaller than 32 x 32 px")
