"""YOLOX experiment settings for D-Fire (2 classes: smoke, fire).

Sizes follow YOLOX's own exps (nano and tiny depthwise-light, s standard).
Augmentation follows YOLOX's defaults for each size.
"""
import os

import torch.nn as nn
from yolox.exp import Exp as BaseExp

SIZES = {
    #        depth  width  depthwise  mosaic_scale  mixup
    "nano": (0.33, 0.25, True, (0.5, 1.5), False),
    "tiny": (0.33, 0.375, False, (0.5, 1.5), False),
    "s": (0.33, 0.50, False, (0.1, 2.0), True),
}


class DFireExp(BaseExp):
    def __init__(self, size="nano", input_size=416, data_dir=None, train_ann="train.json",
                 val_ann="val.json", max_epoch=50, no_aug_epochs=5, warmup_epochs=1,
                 workers=6):
        super().__init__()
        depth, width, depthwise, mosaic_scale, mixup = SIZES[size]
        self.size = size
        self.depth, self.width, self.depthwise = depth, width, depthwise
        self.num_classes = 2
        self.input_size = (input_size, input_size)
        self.test_size = (input_size, input_size)
        self.multiscale_range = 3 if input_size <= 416 else 5
        self.mosaic_scale = mosaic_scale
        self.enable_mixup = mixup
        self.mosaic_prob = 0.5 if size == "nano" else 1.0
        self.data_dir = data_dir or os.path.expanduser("~/Datasets/d-fire/dfire_yolo")
        self.train_ann, self.val_ann = train_ann, val_ann
        self.max_epoch, self.no_aug_epochs, self.warmup_epochs = max_epoch, no_aug_epochs, warmup_epochs
        self.data_num_workers = workers
        self.test_conf, self.nmsthre = 0.001, 0.65
        self.exp_name = f"dfire_{size}_{input_size}"

    def get_model(self):
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps, m.momentum = 1e-3, 0.03

        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels,
                                 act=self.act, depthwise=self.depthwise)
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_channels,
                             act=self.act, depthwise=self.depthwise)
            self.model = YOLOX(backbone, head)
        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        self.model.train()
        return self.model

    def get_dataset(self, cache=False, cache_type="ram"):
        from yolox.data import COCODataset, TrainTransform
        return COCODataset(data_dir=self.data_dir, json_file=self.train_ann, name="",
                           img_size=self.input_size,
                           preproc=TrainTransform(max_labels=50, flip_prob=self.flip_prob,
                                                  hsv_prob=self.hsv_prob),
                           cache=cache, cache_type=cache_type)

    def get_eval_dataset(self, json_file=None, **kwargs):
        from yolox.data import COCODataset, ValTransform
        return COCODataset(data_dir=self.data_dir, json_file=json_file or self.val_ann,
                           name="", img_size=self.test_size, preproc=ValTransform(legacy=False))
