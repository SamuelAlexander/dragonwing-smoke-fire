#!/usr/bin/env python3
"""Compare boxes from IMSDK on the NPU with the same model on the CPU, image by image.

Stage 1, `imsdk` (inside the QIM SDK 2.1 container), one pipeline per image:

    filesrc ! jpegdec ! videoconvert ! NV12 ! qtivtransform ! qtimlvconverter ! tee
      tee. ! filesink                (the exact uint8 tensor IMSDK feeds the model)
      tee. ! qtimltflite (QNN delegate, HTP) ! qtimlpostprocess module=yolov8
             ! text/x-raw ! filesink (IMSDK's decoded boxes)

Stage 2, `compare` (on the host, LiteRT): loads the same .tflite on the CPU
with 8 XNNPACK threads, feeds it each tensor IMSDK produced (so both sides see
identical pixels), decodes with the same confidence floor and a per-class NMS,
maps boxes back to the image like IMSDK (top-left letterbox) and matches the two
sets by label and IoU.

    docker exec -w /home/qimsdk/smoke-fire qimsdk-smoke python3 scripts/board/npu_vs_cpu.py imsdk \
        --model M.tflite --labels models/labels.json --images test-data/npu_vs_cpu/*.jpg --work W
    venv/bin/python scripts/board/npu_vs_cpu.py compare --model M.tflite --labels models/labels.json \
        --work W --out results/npu_vs_cpu
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imsdk_meta  # noqa: E402


def stage_imsdk(a):
    a.work.mkdir(parents=True, exist_ok=True)
    settings = json.dumps({"confidence": a.conf * 100})
    for img in a.images:
        stem = Path(img).stem
        tensor_path, text_path = a.work / f"{stem}.tensor", a.work / f"{stem}.meta"
        pipe = (
            f'filesrc location="{img}" ! jpegdec ! videoconvert ! video/x-raw,format=NV12 ! '
            f'qtivtransform ! qtimlvconverter ! tee name=t '
            f't. ! queue ! filesink location="{tensor_path}" '
            f't. ! queue ! qtimltflite delegate=external '
            f'external-delegate-path=libQnnTFLiteDelegate.so '
            f'external-delegate-options="QNNExternalDelegate,backend_type=htp;" model="{a.model}" ! '
            f"qtimlpostprocess module=yolov8 labels=\"{a.labels}\" results=50 settings='{settings}' ! "
            f'text/x-raw ! filesink location="{text_path}"'
        )
        r = subprocess.run(["gst-launch-1.0", "-q"] + shlex.split(pipe), capture_output=True,
                           text=True, timeout=120)
        ok = r.returncode == 0 and text_path.exists() and tensor_path.exists()
        print(f"{stem}: {'ok' if ok else 'FAILED'} tensor {tensor_path.stat().st_size if tensor_path.exists() else 0} B",
              flush=True)
        if not ok:
            print(r.stdout[-1500:], r.stderr[-1500:])
            sys.exit(1)


def box_iou(a, b):
    b = np.atleast_2d(b)
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes, scores, thr):
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        order = order[1:][box_iou(boxes[i], boxes[order[1:]]) < thr] if order.size > 1 else order[1:]
    return keep


def cpu_detect(interp, x, conf, nms_thr, names):
    inp = interp.get_input_details()[0]
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    outs = {}
    for d in interp.get_output_details():
        v = interp.get_tensor(d["index"])[0]
        s, z = d["quantization"]
        name = d["name"].split(":")[0]
        outs[name] = v.astype(int) if name == "class_idx" else (v.astype(np.float32) - z) * s
    boxes, scores, cls = outs["boxes"], outs["scores"], outs["class_idx"]
    m = scores >= conf
    boxes, scores, cls = boxes[m], scores[m], cls[m]
    dets = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        for k in nms(boxes[idx], scores[idx], nms_thr):
            i = idx[k]
            dets.append({"label": names[c], "score": float(scores[i]), "xyxy_px": boxes[i].tolist()})
    return sorted(dets, key=lambda d: -d["score"])


def xyxy(b):
    x, y, w, h = b
    return np.array([x, y, x + w, y + h])


def stage_compare(a):
    from PIL import Image
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter
    a.out.mkdir(parents=True, exist_ok=True)
    names = [entry["label"] for entry in json.load(open(a.labels))]
    interp = Interpreter(model_path=a.model, num_threads=8)
    interp.allocate_tensors()
    shape = interp.get_input_details()[0]["shape"]
    H, W = int(shape[1]), int(shape[2])
    rows, ious, sdiff = [], [], []
    for meta in sorted(a.work.glob("*.meta")):
        stem = meta.stem
        img = next(Path(a.images_dir).glob(f"{stem}.*"))
        iw, ih = Image.open(img).size
        # qtimlvconverter's buffer can be bigger than the packed tensor
        # (416 x 416 x 3 = 519,168 bytes, then zeros, in a 532,480-byte buffer); drop the tail.
        raw = np.frombuffer((a.work / f"{stem}.tensor").read_bytes(), np.uint8)
        x = raw[: H * W * 3].reshape(shape)
        cpu = cpu_detect(interp, x, a.conf, a.nms, names)
        r = min(W / iw, H / ih)
        for d in cpu:
            x1, y1, x2, y2 = d["xyxy_px"]
            d["xywh_norm"] = [x1 / r / iw, y1 / r / ih, (x2 - x1) / r / iw, (y2 - y1) / r / ih]
        npu = [{"label": b.label, "score": b.confidence / 100.0, "xywh_norm": [b.x, b.y, b.w, b.h]}
               for b in imsdk_meta.parse(meta.read_bytes()).boxes]
        used, pairs = set(), []
        for c in cpu:
            best, bj = 0.0, None
            for j, n in enumerate(npu):
                if j in used or n["label"] != c["label"]:
                    continue
                iou = float(box_iou(xyxy(c["xywh_norm"]), xyxy(n["xywh_norm"]))[0])
                if iou > best:
                    best, bj = iou, j
            if bj is not None and best >= 0.5:
                used.add(bj)
                pairs.append((c, npu[bj], best))
        ious += [p[2] for p in pairs]
        sdiff += [abs(p[0]["score"] - p[1]["score"]) for p in pairs]
        row = {"image": img.name, "cpu": len(cpu), "npu": len(npu), "matched": len(pairs),
               "mean_iou": round(float(np.mean([p[2] for p in pairs])), 4) if pairs else None,
               "cpu_boxes": cpu, "npu_boxes": npu}
        rows.append(row)
        print(f"{img.name}: cpu {len(cpu)} npu {len(npu)} matched {len(pairs)} mean IoU {row['mean_iou']}")
    tot = {k: sum(r[k] for r in rows) for k in ("cpu", "npu", "matched")}
    summary = {"model": Path(a.model).name, "images": len(rows), "conf": a.conf, "nms": a.nms, **tot,
               "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
               "min_iou": round(float(np.min(ious)), 4) if ious else None,
               "max_score_diff": round(float(np.max(sdiff)), 4) if sdiff else None,
               "cmd": " ".join(sys.argv)}
    (a.out / "per_image.json").write_text(json.dumps(rows, indent=1))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["imsdk", "compare"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--images-dir", default="test-data/npu_vs_cpu")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--nms", type=float, default=0.50)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    stage_imsdk(a) if a.stage == "imsdk" else stage_compare(a)


if __name__ == "__main__":
    main()
