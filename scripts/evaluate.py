"""COCO-style mAP of a YOLOX checkpoint on a D-Fire split (pycocotools).

    python scripts/evaluate.py runs/<run>/best.pth --split test
Prints mAP@0.5:0.95, mAP@0.5 and per-class AP@0.5, and writes them as JSON
next to the checkpoint (or to --out).
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "YOLOX"))
from pycocotools.cocoeval import COCOeval  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

from dfire_exp import DFireExp  # noqa: E402


@torch.no_grad()
def evaluate(model, exp, json_file, device, batch_size=16, workers=4, limit=0):
    """Run the model over a split; return a dict of metrics."""
    ds = exp.get_eval_dataset(json_file=json_file)
    idx = list(range(len(ds))) if not limit else list(range(min(limit, len(ds))))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=batch_size,
                                         num_workers=workers, shuffle=False)
    was_training = model.training
    model.eval()
    dets, t0 = [], time.time()
    for imgs, _, info_imgs, ids in loader:
        out = model(imgs.float().to(device))
        out = postprocess(out.cpu(), exp.num_classes, exp.test_conf, exp.nmsthre)
        for o, h, w, img_id in zip(out, info_imgs[0], info_imgs[1], ids):
            if o is None:
                continue
            r = min(exp.test_size[0] / float(h), exp.test_size[1] / float(w))
            b = o[:, :4] / r
            for (x1, y1, x2, y2), s1, s2, c in zip(b.tolist(), o[:, 4].tolist(),
                                                   o[:, 5].tolist(), o[:, 6].tolist()):
                dets.append({"image_id": int(img_id), "category_id": int(c),
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s1 * s2})
    if was_training:
        model.train()
    gt = ds.coco
    res = {"split": json_file, "images": len(idx), "detections": len(dets),
           "seconds": round(time.time() - t0, 1)}
    if not dets:
        return {**res, "mAP50_95": 0.0, "mAP50": 0.0}
    dt = gt.loadRes(dets)
    E = COCOeval(gt, dt, "bbox")
    E.params.imgIds = [ds.ids[i] for i in idx]
    E.evaluate()
    E.accumulate()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.summarize()
    res.update({"mAP50_95": round(float(E.stats[0]), 4), "mAP50": round(float(E.stats[1]), 4),
                "summary": buf.getvalue()})
    # per-class AP@0.5: precision[T, R, K, A, M], T index 0 is IoU 0.5, area all, maxDets 100
    p = E.eval["precision"][0, :, :, 0, -1]
    for k, cat in enumerate(sorted(gt.cats)):
        v = p[:, k]
        res[f"AP50_{gt.cats[cat]['name']}"] = round(float(v[v > -1].mean()), 4) if (v > -1).any() else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    exp = DFireExp(**ck["exp_args"], data_dir=args.data_dir)
    model = exp.get_model()
    model.load_state_dict(ck["model"])
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device).eval()
    res = evaluate(model, exp, f"{args.split}.json", device, limit=args.limit)
    res["checkpoint"] = str(args.ckpt)
    res["epoch"] = ck.get("epoch")
    print(res.pop("summary", ""))
    print(json.dumps(res, indent=1))
    out = args.out or args.ckpt.with_name(f"eval_{args.split}.json")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
