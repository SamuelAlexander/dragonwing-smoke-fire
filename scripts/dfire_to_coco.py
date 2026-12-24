"""Convert D-Fire's YOLO-format labels to COCO JSON, one file per split.

D-Fire ships images and YOLO labels (class xc yc w h, normalized) in
train/val/test folders, with class 0 = smoke and 1 = fire. YOLOX's data loader
and pycocotools both read COCO JSON, so we write
<root>/annotations/{train,val,test}.json with file names relative to <root>.

It also prints the image and box counts, to check the copy against the
numbers in D-Fire's README (21,527 images, 14,692 fire and 11,865 smoke boxes).

    python scripts/dfire_to_coco.py ~/Datasets/d-fire/dfire_yolo
    python scripts/dfire_to_coco.py ROOT --subset 2000 --seed 0   # adds train_2000.json
"""
import argparse
import json
import random
from pathlib import Path

from PIL import Image

CLASSES = ["smoke", "fire"]  # D-Fire's own order: label 0 is smoke, 1 is fire


def convert(root: Path, split: str):
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    images, annotations = [], []
    counts = {"images": 0, "smoke": 0, "fire": 0, "empty": 0, "public": 0, "dropped": 0}
    for img_id, img_path in enumerate(sorted(img_dir.glob("*.jpg"))):
        with Image.open(img_path) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": f"{split}/images/{img_path.name}",
                       "width": w, "height": h})
        counts["images"] += 1
        counts["public"] += img_path.name.startswith("PublicDataset")
        lbl = lbl_dir / (img_path.stem + ".txt")
        lines = lbl.read_text().split("\n") if lbl.exists() else []
        n = 0
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
            x1 = max(0.0, (xc - bw / 2) * w)
            y1 = max(0.0, (yc - bh / 2) * h)
            x2 = min(float(w), (xc + bw / 2) * w)
            y2 = min(float(h), (yc + bh / 2) * h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                counts["dropped"] += 1
                continue
            annotations.append({"id": len(annotations) + 1, "image_id": img_id,
                                "category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            counts[CLASSES[c]] += 1
            n += 1
        counts["empty"] += n == 0
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)]}
    return coco, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--subset", type=int, default=0, help="also write a random train subset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.root / "annotations"
    out.mkdir(exist_ok=True)
    total = {}
    for split in ["train", "val", "test"]:
        coco, counts = convert(args.root, split)
        (out / f"{split}.json").write_text(json.dumps(coco))
        print(split, counts)
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
        if split == "train" and args.subset:
            rng = random.Random(args.seed)
            keep = {im["id"] for im in rng.sample(coco["images"], args.subset)}
            sub = {"images": [im for im in coco["images"] if im["id"] in keep],
                   "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
                   "categories": coco["categories"]}
            (out / f"train_{args.subset}.json").write_text(json.dumps(sub))
            print(f"train_{args.subset}", len(sub["images"]), "images",
                  len(sub["annotations"]), "boxes")
    print("total", total)


if __name__ == "__main__":
    main()
