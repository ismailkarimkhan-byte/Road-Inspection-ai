"""mAP evaluation for predictions produced outside Ultralytics' validator.

Needed to compare inference variants (image preprocessing, tiling) that
`model.val()` cannot express. Matching follows Ultralytics' `match_predictions`
(same class, greedy by IoU, one prediction per target, 10 IoU thresholds
0.50:0.95) and the final numbers come from Ultralytics' own `ap_per_class`,
so a baseline run here should reproduce `model.val()` closely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (n×4) and b (m×4) in x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_predictions(pred_boxes, pred_cls, gt_boxes, gt_cls) -> np.ndarray:
    """Boolean (n_pred × 10): is each prediction a true positive at each IoU threshold?"""
    pred_boxes, gt_boxes = np.asarray(pred_boxes, float).reshape(-1, 4), np.asarray(gt_boxes, float).reshape(-1, 4)
    pred_cls, gt_cls = np.asarray(pred_cls, int), np.asarray(gt_cls, int)
    correct = np.zeros((len(pred_boxes), len(IOU_THRESHOLDS)), bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return correct
    iou = box_iou(gt_boxes, pred_boxes) * (gt_cls[:, None] == pred_cls[None, :])  # targets × preds
    for i, thr in enumerate(IOU_THRESHOLDS):
        matches = np.array(np.nonzero(iou >= thr)).T  # (target, pred)
        if len(matches):
            if len(matches) > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


@dataclass
class MapAccumulator:
    tp: list = field(default_factory=list)
    conf: list = field(default_factory=list)
    pred_cls: list = field(default_factory=list)
    target_cls: list = field(default_factory=list)

    def add(self, pred_boxes, pred_conf, pred_cls, gt_boxes, gt_cls) -> None:
        self.tp.append(match_predictions(pred_boxes, pred_cls, gt_boxes, gt_cls))
        self.conf.append(np.asarray(pred_conf, float).ravel())
        self.pred_cls.append(np.asarray(pred_cls, int).ravel())
        self.target_cls.append(np.asarray(gt_cls, int).ravel())

    def compute(self, names: dict[int, str]) -> dict:
        from ultralytics.utils.metrics import ap_per_class

        tp = np.concatenate(self.tp) if self.tp else np.zeros((0, 10), bool)
        conf = np.concatenate(self.conf) if self.conf else np.zeros(0)
        pcls = np.concatenate(self.pred_cls) if self.pred_cls else np.zeros(0, int)
        tcls = np.concatenate(self.target_cls) if self.target_cls else np.zeros(0, int)
        if len(tcls) == 0:
            raise ValueError("No ground-truth boxes to evaluate against")
        res = ap_per_class(tp, conf, pcls, tcls, names=names)
        _, _, p, r, _, ap, classes = res[:7]
        per_class = {names[int(c)]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                                     "mAP50": round(float(ap[i, 0]), 4), "mAP50_95": round(float(ap[i].mean()), 4)}
                     for i, c in enumerate(classes)}
        return {"precision": round(float(p.mean()), 4), "recall": round(float(r.mean()), 4),
                "mAP50": round(float(ap[:, 0].mean()), 4), "mAP50_95": round(float(ap.mean()), 4),
                "per_class": per_class, "n_predictions": int(len(conf)), "n_targets": int(len(tcls))}
