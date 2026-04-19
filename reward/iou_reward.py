# adaptrack/reward/iou_reward.py
# r₁ = IoU(b_t, b*_t) — Primary tracking accuracy reward
#
# WHY THIS IS r₁ (PRIMARY):
#   The fundamental goal of tracking is accurate localization.
#   IoU directly measures overlap between predicted and ground-truth
#   bounding boxes. It is the most honest signal of tracking quality.
#
# RANGE: [0.0, 1.0]
#   0.0 = no overlap (complete failure)
#   1.0 = perfect overlap (ideal)
#
# NOTE ON TEST TIME:
#   IoU requires ground truth — only available during TRAINING.
#   At test/deployment time, r₁ is replaced by r₂ (confidence proxy).

import torch
from typing import Union


BBox = Union[torch.Tensor, list]   # (x, y, w, h) normalized [0,1]


def _to_xyxy(bbox: torch.Tensor) -> torch.Tensor:
    """
    Convert (x_center, y_center, w, h) → (x1, y1, x2, y2)

    WHY CENTER FORMAT:
        OSTrack outputs center-format bboxes.
        IoU computation requires corner format.
    """
    cx, cy, w, h = bbox[..., 0], bbox[..., 1], bbox[..., 2], bbox[..., 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


def compute_iou(pred: torch.Tensor,
                gt:   torch.Tensor,
                eps:  float = 1e-7) -> torch.Tensor:
    """
    Standard IoU between two bounding boxes.

    Args:
        pred : [..., 4] — predicted bbox (cx, cy, w, h)
        gt   : [..., 4] — ground truth   (cx, cy, w, h)
        eps  : small value for numerical stability

    Returns:
        iou  : [...] — IoU score ∈ [0, 1]
    """
    pred_xyxy = _to_xyxy(pred)
    gt_xyxy   = _to_xyxy(gt)

    # Intersection
    inter_x1 = torch.max(pred_xyxy[..., 0], gt_xyxy[..., 0])
    inter_y1 = torch.max(pred_xyxy[..., 1], gt_xyxy[..., 1])
    inter_x2 = torch.min(pred_xyxy[..., 2], gt_xyxy[..., 2])
    inter_y2 = torch.min(pred_xyxy[..., 3], gt_xyxy[..., 3])

    inter_w   = (inter_x2 - inter_x1).clamp(min=0)
    inter_h   = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    # Union
    pred_area = pred[..., 2] * pred[..., 3]
    gt_area   = gt[...,   2] * gt[...,   3]
    union_area = pred_area + gt_area - inter_area + eps

    return inter_area / union_area


def compute_giou(pred: torch.Tensor,
                 gt:   torch.Tensor,
                 eps:  float = 1e-7) -> torch.Tensor:
    """
    Generalized IoU — penalizes non-overlapping boxes more smoothly.

    GIoU = IoU - |C \ (A ∪ B)| / |C|
    where C = smallest enclosing box of pred and gt.

    WHY GIoU OVER IoU:
        When pred and gt don't overlap, IoU = 0 for ALL non-overlapping
        cases — no gradient signal. GIoU gives a negative score and
        provides gradient even when boxes don't overlap.

    RANGE: [-1, 1]
        We shift to [0, 1] by: r₁ = (GIoU + 1) / 2
    """
    pred_xyxy = _to_xyxy(pred)
    gt_xyxy   = _to_xyxy(gt)

    # IoU
    iou = compute_iou(pred, gt, eps)

    # Enclosing box
    enc_x1 = torch.min(pred_xyxy[..., 0], gt_xyxy[..., 0])
    enc_y1 = torch.min(pred_xyxy[..., 1], gt_xyxy[..., 1])
    enc_x2 = torch.max(pred_xyxy[..., 2], gt_xyxy[..., 2])
    enc_y2 = torch.max(pred_xyxy[..., 3], gt_xyxy[..., 3])

    enc_area = ((enc_x2 - enc_x1) * (enc_y2 - enc_y1)).clamp(min=eps)

    pred_area = pred[..., 2] * pred[..., 3]
    gt_area   = gt[...,   2] * gt[...,   3]
    union_area = pred_area + gt_area - iou * (pred_area + gt_area - eps)

    giou = iou - (enc_area - union_area) / enc_area
    return giou


class IoUReward:
    """
    r₁ — Primary IoU-based tracking accuracy reward.

    FORMULA:
        r₁ = (GIoU(b_t, b*_t) + 1) / 2   ∈ [0, 1]

    DESIGN CHOICES:
        - Uses GIoU instead of plain IoU for smoother gradients
        - Shifted to [0,1] range for consistent reward scaling
    """

    def __init__(self, use_giou: bool = True):
        self.use_giou = use_giou

    def compute(self,
                pred_bbox: torch.Tensor,
                gt_bbox:   torch.Tensor) -> float:
        """
        Args:
            pred_bbox : [4] — predicted (cx, cy, w, h) normalized
            gt_bbox   : [4] — ground truth (cx, cy, w, h) normalized

        Returns:
            r1 : float ∈ [0, 1]
        """
        if self.use_giou:
            score = compute_giou(pred_bbox, gt_bbox)
            return float((score.item() + 1.0) / 2.0)
        else:
            return float(compute_iou(pred_bbox, gt_bbox).item())