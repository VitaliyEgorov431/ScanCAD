import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision
from PIL import Image, ImageChops, ImageDraw, ImageOps
from scipy.optimize import linear_sum_assignment
from torch import nn
from torchvision.models.detection import MaskRCNN, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.roi_heads import expand_boxes, expand_masks, paste_mask_in_image
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops.misc import FrozenBatchNorm2d


SIDE = 896
EPOCHS = 8
SEED = 17301
SCORES = (.05, .15, .25, .35, .45, .55, .65, .75, .85, .95)
DATA = Path("inst_data")
CKPT = Path("instance-model")
PRED = Path("instance-pred")
COCO = Path("maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth")


def json_write(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path, payload):
    tmp = path.with_suffix(".pth.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


class CompactTransform(GeneralizedRCNNTransform):
    # Each input and its targets have already been jointly resized. Keep ROI masks
    # compact on the GPU; paste each separately at native resolution on the CPU.
    def resize(self, image, target=None):
        return image, target

    def postprocess(self, result, image_shapes, original_image_sizes):
        assert image_shapes == original_image_sizes
        return result


def build(pretrained):
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3)
    sizes = ((16,), (32,), (64,), (128,), (256,))
    anchors = AnchorGenerator(sizes, ((1 / 16, 1, 16),) * len(sizes))
    model = MaskRCNN(backbone, num_classes=91, rpn_anchor_generator=anchors,
                     box_detections_per_img=200, box_score_thresh=min(SCORES),
                     box_nms_thresh=.55, box_batch_size_per_image=256,
                     rpn_post_nms_top_n_train=1200, rpn_post_nms_top_n_test=800)
    if pretrained:
        if COCO.exists():
            assert sha(COCO).startswith("bf2d0c1e"), "COCO checkpoint fingerprint mismatch"
            state = torch.load(COCO, map_location="cpu", weights_only=True)
        else:
            state = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True, check_hash=True)
        model.load_state_dict(state, strict=True)
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            module.eps = 0.0  # COCO_V1's published BatchNorm convention.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    predictor = model.roi_heads.mask_predictor
    predictor.mask_fcn_logits = nn.Conv2d(predictor.mask_fcn_logits.in_channels, 2, 1)
    model.transform = CompactTransform(SIDE, SIDE, model.transform.image_mean, model.transform.image_std)
    return model


@torch.no_grad()
def detect(model, image, native, threshold):
    result = model([image.to(next(model.parameters()).device)])[0]
    keep = result["scores"] >= threshold
    scores = result["scores"][keep].float().cpu().tolist()
    masks, factor = expand_masks(result["masks"][keep].float().cpu(), padding=1)
    width, height = native
    model_h, model_w = image.shape[-2:]
    scale = torch.tensor([width / model_w, height / model_h] * 2)
    boxes = expand_boxes(result["boxes"][keep].float().cpu() * scale, factor).to(torch.int64)
    items = []
    for mask, box, score in zip(masks, boxes, scores):
        x0, y0, x1, y1 = box.tolist()
        left, top = max(x0, 0), max(y0, 0)
        right, bottom = min(x1 + 1, width), min(y1 + 1, height)
        if right <= left or bottom <= top:
            continue
        local = box - torch.tensor([left, top, left, top])
        pasted = paste_mask_in_image(mask[0], local, bottom - top, right - left)
        binary = (pasted >= .5).numpy()
        if np.any(binary):
            items.append(((left, top, right, bottom), binary, score))
    return items, len(scores) - len(items)
