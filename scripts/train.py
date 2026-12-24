"""Fine-tune YOLOX on D-Fire, on Apple MPS, CUDA or CPU.

YOLOX's own Trainer is written for CUDA (device calls, AMP, distributed), so
this is a plain single-device loop around YOLOX's model, loss, data loader,
optimizer, LR schedule and EMA. Starts from the COCO checkpoint with the
2-class prediction layers re-initialised.

    python scripts/train.py --size nano --input 416 --epochs 50 --out runs/nano416
    python scripts/train.py --size s --input 640 --epochs 1 --max-iters 60 --out runs/timing
"""
import argparse
import json
import random
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "YOLOX"))
from yolox.utils import ModelEMA  # noqa: E402

from dfire_exp import DFireExp  # noqa: E402
from evaluate import evaluate  # noqa: E402

WEIGHTS = Path(os.path.expanduser("~/Datasets/yolox-weights"))


def load_coco_weights(model, size):
    ck = torch.load(WEIGHTS / f"yolox_{size}.pth", map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    keep = {k: v for k, v in ck.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    return len(keep), len(own)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="nano", choices=["nano", "tiny", "s"])
    ap.add_argument("--input", type=int, default=416)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--no-aug-epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--train-ann", default="train.json")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-limit", type=int, default=0, help="val images per eval (0 = all)")
    ap.add_argument("--max-iters", type=int, default=0, help="stop after N iterations (timing)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--data-dir", default=None, help="D-Fire root (default ~/Datasets/d-fire/dfire_yolo)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                    ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train.log", "a")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    exp_args = dict(size=args.size, input_size=args.input, train_ann=args.train_ann,
                    max_epoch=args.epochs, no_aug_epochs=min(args.no_aug_epochs, args.epochs),
                    workers=args.workers)
    exp = DFireExp(**exp_args, data_dir=args.data_dir)
    torch.manual_seed(0)
    model = exp.get_model()
    n_loaded, n_total = load_coco_weights(model, args.size)
    say(f"cmd: python {' '.join(sys.argv)}")
    say(f"torch {torch.__version__} device {args.device}; COCO weights: {n_loaded}/{n_total} tensors")
    model.to(args.device).train()

    loader = exp.get_data_loader(batch_size=args.batch, is_distributed=False, no_aug=False)
    iters_per_epoch = len(loader)
    optimizer = exp.get_optimizer(args.batch)
    lr_sched = exp.get_lr_scheduler(exp.basic_lr_per_img * args.batch, iters_per_epoch)
    ema = ModelEMA(model, 0.9998)
    use_amp = args.amp and args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best = 0, -1.0
    if args.resume and (args.out / "last.pth").exists():
        ck = torch.load(args.out / "last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["train_model"])
        ema.ema.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"] + 1, ck.get("best", -1.0)
        ema.updates = start_epoch * iters_per_epoch
        say(f"resumed at epoch {start_epoch}")
    say(f"{len(loader.dataset)} train images, batch {args.batch}, {iters_per_epoch} iters/epoch")

    it_global = start_epoch * iters_per_epoch
    data_iter = iter(loader)
    tsize = exp.input_size
    lo, hi = exp.input_size[0] // 32 - exp.multiscale_range, exp.input_size[0] // 32 + exp.multiscale_range
    for epoch in range(start_epoch, args.epochs):
        if epoch >= args.epochs - exp.no_aug_epochs and not model.head.use_l1:   # also after a resume
            say("no-aug epochs: mosaic off, L1 loss on")
            loader.close_mosaic()  # flips the sampler's flag here; the workers keep running
            model.head.use_l1 = True
        t_epoch, t_data, t_step = time.time(), 0.0, 0.0
        for it in range(iters_per_epoch):
            t0 = time.time()
            inps, targets, _, _ = next(data_iter)
            inps = inps.to(args.device, non_blocking=True).float()
            targets = targets.to(args.device).float()
            targets.requires_grad = False
            inps, targets = exp.preprocess(inps, targets, tsize)
            t1 = time.time()
            with torch.autocast("cuda", enabled=use_amp):
                out = model(inps, targets)
            loss = out["total_loss"]
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            it_global += 1
            lr = lr_sched.update_lr(it_global)
            for g in optimizer.param_groups:
                g["lr"] = lr
            if args.device == "mps":
                torch.mps.synchronize()
            elif args.device == "cuda":
                torch.cuda.synchronize()
            t2 = time.time()
            t_data += t1 - t0
            t_step += t2 - t1
            if (it + 1) % 20 == 0 or it == 0:
                done = it + 1
                eta = (time.time() - t_epoch) / done * (iters_per_epoch - done)
                say(f"ep {epoch + 1}/{args.epochs} it {done}/{iters_per_epoch} "
                    f"loss {loss.item():.3f} iou {float(out['iou_loss']):.3f} "
                    f"obj {float(out['conf_loss']):.3f} cls {float(out['cls_loss']):.3f} "
                    f"lr {lr:.2e} data {t_data / done * 1000:.0f}ms step {t_step / done * 1000:.0f}ms "
                    f"epoch eta {eta / 60:.1f}min size {tuple(inps.shape[2:])}")
            if args.max_iters and it_global >= args.max_iters:
                say(f"timing stop: {args.max_iters} iters, mean step {t_step / (it + 1):.3f}s, "
                    f"mean data wait {t_data / (it + 1):.3f}s, "
                    f"projected epoch {(time.time() - t_epoch) / (it + 1) * iters_per_epoch / 60:.1f} min")
                return
            # multi-scale training: a new input size every 10 iterations, as YOLOX does
            # (off in the no-aug epochs, so the last epochs train at the export size)
            if it_global % 10 == 0:
                no_aug = epoch >= args.epochs - exp.no_aug_epochs
                tsize = exp.input_size if no_aug else (32 * random.randint(lo, hi),) * 2
        say(f"epoch {epoch + 1} done in {(time.time() - t_epoch) / 60:.1f} min")
        ck = {"model": ema.ema.state_dict(), "train_model": model.state_dict(),
              "optimizer": optimizer.state_dict(), "epoch": epoch, "exp_args": exp_args, "best": best}
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            res = evaluate(ema.ema, exp, "val.json", args.device, limit=args.eval_limit, workers=0)
            res.pop("summary", None)
            say(f"val epoch {epoch + 1}: {json.dumps(res)}")
            if res["mAP50"] > best:
                best = ck["best"] = res["mAP50"]
                torch.save({k: ck[k] for k in ("model", "epoch", "exp_args", "best")},
                           args.out / "best.pth")
                say(f"new best mAP50 {best:.4f}")
        torch.save(ck, args.out / "last.pth")


if __name__ == "__main__":
    main()
