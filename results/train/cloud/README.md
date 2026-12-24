# YOLOX-s 640 on D-Fire, trained on a rented RTX 4090

Run on 2026-12-10, 09:52 to 11:45 UTC, on a RunPod secure-cloud RTX 4090
(`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, torch 2.8.0+cu128). Started from this computer with:

    scripts/cloud/launch_pod.sh up        # the pod
    scripts/cloud/launch_pod.sh watchdog  # deletes the pod at the cost cap
    scripts/cloud/launch_pod.sh start     # runs, on the pod: bash scripts/cloud/pod_train.sh s 640 60

which on the pod ran:

    python scripts/train.py --size s --input 640 --epochs 60 --batch 32 --workers 16 --amp \
      --eval-every 5 --data-dir /root/Datasets/d-fire/dfire_yolo --out runs/s640 --resume
    python scripts/evaluate.py runs/s640/best.pth --split test --data-dir /root/Datasets/d-fire/dfire_yolo

Files: `pod_train.log` (whole pod script: dataset checksum, split counts, training), `train.log`
(training only), `eval_test.json` (test split). The weights (`best.pth`, epoch 60, 36 MB) stay out of git.

## Test split (4,306 images)

| Metric | Value |
|---|---|
| mAP@0.5 | 0.787 |
| mAP@0.5:0.95 | 0.451 |
| AP@0.5 smoke | 0.843 |
| AP@0.5 fire | 0.730 |

## Validation every 5 epochs (1,722 images)

| Epoch | mAP@0.5 | mAP@0.5:0.95 | AP@0.5 smoke | AP@0.5 fire |
|---|---|---|---|---|
| 5 | 0.612 | 0.299 | 0.627 | 0.596 |
| 10 | 0.606 | 0.308 | 0.548 | 0.664 |
| 15 | 0.680 | 0.354 | 0.687 | 0.673 |
| 20 | 0.747 | 0.412 | 0.785 | 0.709 |
| 25 | 0.736 | 0.414 | 0.779 | 0.693 |
| 30 | 0.748 | 0.419 | 0.788 | 0.707 |
| 35 | 0.757 | 0.424 | 0.795 | 0.719 |
| 40 | 0.755 | 0.424 | 0.795 | 0.715 |
| 45 | 0.752 | 0.423 | 0.793 | 0.712 |
| 50 | 0.752 | 0.421 | 0.793 | 0.712 |
| 55 | 0.749 | 0.418 | 0.790 | 0.709 |
| 60 | 0.802 | 0.462 | 0.842 | 0.762 |

The plateau from epoch 20 to 55 breaks in the last five epochs, which train without mosaic
augmentation and with the L1 box loss, at the 640 export size (YOLOX's standard schedule).

## Time and cost

Epochs took 1.3 to 2.1 min (485 iterations, batch 32): 24 of the 60 took 1.9 to 2.1 min, the last ones 1.3 min. The pod
ran 1.935 h at $0.89/h, about $1.72 by the launcher's clock (`pod.json`);
RunPod's billing record (`runpodctl billing pods`) showed $0.89 at deletion and $1.27 at
19:35 WIB; the clock figure is the upper bound.
