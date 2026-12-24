"""Compile a D-Fire YOLOX checkpoint to a w8a8 TFLite for the IQ-9075 with Qualcomm AI Hub.

The exported graph has the same inputs and outputs as the YOLOX model in
Qualcomm's IMSDK samples, so IMSDK's `qtimlpostprocess module=yolov8` can
decode it:
    image      uint8 [1, H, W, 3]  RGB, 0-255 (quantized from 0-1)
    boxes      [1, N, 4]  x1 y1 x2 y2 in input pixels
    scores     [1, N]     objectness x best class probability
    class_idx  uint8 [1, N]  0 = smoke, 1 = fire
The box decoding is inside the graph, so the host only filters and runs NMS. That
wrapper (Exportable below) is adapted from the YOLOX model in Qualcomm AI Hub Models,
Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries, BSD-3-Clause:
LICENSES/BSD-3-Clause-Qualcomm-AI-Hub-Models.txt.

YOLOX trains on BGR images (OpenCV). The camera path feeds RGB, so instead of
a channel swap at run time the first convolution's input channels are
permuted once here. `--check` confirms the RGB graph matches the BGR model.

    python scripts/export_aihub.py runs/nano416/best.pth --out models/dfire_nano416 --check
    python scripts/export_aihub.py CKPT --out DIR --calib 200 --submit
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "YOLOX"))
from yolox.models.network_blocks import SiLU  # noqa: E402
from yolox.utils import meshgrid, replace_module  # noqa: E402

from dfire_exp import DFireExp  # noqa: E402

DATA = Path(os.path.expanduser("~/Datasets/d-fire/dfire_yolo"))


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    exp = DFireExp(**ck["exp_args"])
    model = exp.get_model()
    model.load_state_dict(ck["model"])
    model.eval()
    return model, exp


def bgr_to_rgb_first_conv(model):
    """Permute the stem convolution's input channels so the model takes RGB.

    YOLOX's Focus stem stacks four 2x2-subsampled copies of the image along
    channels (12 = 4 x BGR) before its first convolution; reverse each triple."""
    conv = model.backbone.backbone.stem.conv.conv
    w = conv.weight.data
    perm = [g * 3 + (2 - c) for g in range(4) for c in range(3)]
    conv.weight.data = w[:, perm].clone()


class Exportable(nn.Module):
    """YOLOX with its box decoding in the graph (adapted from Qualcomm AI Hub Models, BSD-3-Clause)."""

    def __init__(self, model):
        super().__init__()
        self.model = replace_module(model, nn.SiLU, SiLU)  # plain x*sigmoid(x), as AI Hub's wrapper

    def forward(self, image):
        head = self.model.head
        fpn = self.model.backbone(image * 255.0)
        xy_list, sc_list, hw = [], [], []
        for k, x in enumerate(fpn):
            x = head.stems[k](x)
            cls_out = head.cls_preds[k](head.cls_convs[k](x))
            reg_feat = head.reg_convs[k](x)
            reg_out = head.reg_preds[k](reg_feat)
            obj_out = head.obj_preds[k](reg_feat)
            xy_list.append(reg_out)
            sc_list.append(torch.cat((obj_out.sigmoid(), cls_out.sigmoid()), 1))
            hw.append(x.shape[-2:])
        grids, strides = [], []
        for (h, w), s in zip(hw, head.strides):
            yv, xv = meshgrid([torch.arange(h), torch.arange(w)])
            g = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(g)
            strides.append(torch.full((1, g.shape[1], 1), s))
        grids = torch.cat(grids, 1).float()
        strides = torch.cat(strides, 1).float()
        raw = torch.cat([x.flatten(start_dim=2) for x in xy_list], 2).permute(0, 2, 1)
        scores = torch.cat([x.flatten(start_dim=2) for x in sc_list], 2).permute(0, 2, 1)
        xy = (raw[..., 0:2] + grids) * strides
        wh = torch.exp(raw[..., 2:4]) * strides
        boxes = torch.cat([xy - wh / 2, xy + wh / 2], -1)
        conf, cls = scores.split_with_sizes([1, scores.shape[-1] - 1], dim=-1)
        best, idx = torch.max(cls, -1, keepdim=False)
        return boxes, best * conf.squeeze(-1), idx.to(torch.uint8)


def letterbox(img, size, pad=114):
    """Scale to fit, pad right/bottom: 114 in YOLOX evaluation, 0 (black) in IMSDK."""
    r = min(size / img.shape[0], size / img.shape[1])
    out = np.full((size, size, 3), pad, np.uint8)
    rs = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)), interpolation=cv2.INTER_LINEAR)
    out[: rs.shape[0], : rs.shape[1]] = rs
    return out, r


def calibration_images(n, size, seed=0):
    files = sorted((DATA / "train" / "images").glob("*.jpg"))
    files = [f for f in files if not f.name.startswith("PublicDataset")]
    rng = random.Random(seed)
    picks = rng.sample(files, n)
    arrs = []
    for f in picks:
        rgb = cv2.cvtColor(letterbox(cv2.imread(str(f)), size, pad=0)[0], cv2.COLOR_BGR2RGB)
        arrs.append((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    return arrs, [f.name for f in picks]


def check_images(n_per_class=2):
    """The first test images (by name, PublicDataset excluded) that hold smoke, then fire."""
    picked = []
    for cls in ("0", "1"):
        hits = []
        for f in sorted((DATA / "test" / "images").glob("*.jpg")):
            lab = DATA / "test" / "labels" / (f.stem + ".txt")
            if f.name.startswith("PublicDataset") or not lab.exists() or f in picked:
                continue
            if any(line.split()[:1] == [cls] for line in lab.read_text().splitlines()):
                hits.append(f)
                if len(hits) == n_per_class:
                    break
        picked += hits
    return picked


def check(model_bgr, wrapped, size):
    """The RGB export graph must give the BGR training model's boxes and scores."""
    for f in check_images():
        lb, _ = letterbox(cv2.imread(str(f)), size)
        bgr = torch.from_numpy(lb.transpose(2, 0, 1)).float()[None]
        with torch.no_grad():
            ref = model_bgr(bgr)[0]  # [N, 4 + 1 + 2] xc yc w h obj cls...
            rgb = torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).float()[None] / 255
            boxes, scores, idx = wrapped(rgb)
        ref_scores, ref_idx = (ref[:, 5:].max(-1).values * ref[:, 4]), ref[:, 5:].argmax(-1)
        ref_boxes = torch.cat([ref[:, :2] - ref[:, 2:4] / 2, ref[:, :2] + ref[:, 2:4] / 2], -1)
        d_box = (boxes[0] - ref_boxes).abs().max().item()
        d_sc = (scores[0] - ref_scores).abs().max().item()
        same_cls = (idx[0].long() == ref_idx).float().mean().item()
        print(f"check on {f.name}: max box diff {d_box:.4f} px, max score diff {d_sc:.6f}, "
              f"class agreement {same_cls:.4f}, top score {scores.max().item():.3f}")
        assert d_box < 0.05 and d_sc < 1e-4, "RGB export graph does not match the BGR model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=int, default=200)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--submit", action="store_true", help="run the AI Hub jobs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model, exp = load_model(args.ckpt)
    size = exp.input_size[0]
    import copy
    model_bgr = copy.deepcopy(model)
    model_bgr.head.decode_in_inference = True
    bgr_to_rgb_first_conv(model)
    wrapped = Exportable(model).eval()
    if args.check:
        check(model_bgr, wrapped, size)
    example = torch.rand(1, 3, size, size)
    traced = torch.jit.trace(wrapped, example, check_trace=False)
    if not args.submit:
        return

    import qai_hub as hub
    device = hub.Device(attributes="chipset:qualcomm-qcs9075")
    spec = {"image": ((1, 3, size, size), "float32")}
    log = {"checkpoint": str(args.ckpt), "input": size}
    j1 = hub.submit_compile_job(model=traced, input_specs=spec, device=device,
                                name=f"{args.out.name}-onnx",
                                options="--target_runtime onnx --output_names boxes,scores,class_idx")
    log["onnx_compile_job"] = j1.job_id
    print("onnx compile", j1.job_id, flush=True)
    calib, names = calibration_images(args.calib, size)
    log["calibration_images"] = names
    j2 = hub.submit_quantize_job(model=j1.get_target_model(), calibration_data={"image": calib},
                                 weights_dtype=hub.QuantizeDtype.INT8,
                                 activations_dtype=hub.QuantizeDtype.INT8,
                                 name=f"{args.out.name}-w8a8")
    log["quantize_job"] = j2.job_id
    print("quantize", j2.job_id, flush=True)
    opts = ("--target_runtime tflite --output_names boxes,scores,class_idx "
            "--force_channel_last_input image --quantize_io --quantize_io_type uint8")
    j3 = hub.submit_compile_job(model=j2.get_target_model(), device=device,
                                name=f"{args.out.name}-tflite", options=opts)
    log["tflite_compile_job"] = j3.job_id
    log["tflite_compile_options"] = opts
    print("tflite compile", j3.job_id, flush=True)
    target = args.out / f"{args.out.name}_w8a8.tflite"
    j3.get_target_model().download(str(target))
    log["tflite"] = str(target)
    (args.out / "aihub_jobs.json").write_text(json.dumps(log, indent=1))
    print("saved", target)


if __name__ == "__main__":
    main()
