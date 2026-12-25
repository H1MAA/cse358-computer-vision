"""mAP with torchmetrics, plus per-detection IoU matching for example figures."""
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou


def mean_average_precision(predictions, targets):
    """COCO-style mAP (IoU 0.50:0.95), mAP@0.5 and mAP@0.75 as floats."""
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.update(predictions, targets)
    result = metric.compute()
    return {k: float(result[k]) for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}


def match_detections(prediction, target, iou_threshold=0.5):
    """Pair each predicted box with its best-overlapping ground-truth box.

    Returns a list of dicts (pred index, gt index, iou, correct), where
    correct means IoU >= iou_threshold and the same class. Crowd boxes are
    skipped. The 2025 notebook ignored the class here, so a box around the
    right object with the wrong label still counted as a success.
    """
    keep = target["iscrowd"] == 0 if "iscrowd" in target else torch.ones(len(target["labels"]), dtype=torch.bool)
    gt_boxes, gt_labels = target["boxes"][keep], target["labels"][keep]
    if len(prediction["boxes"]) == 0 or len(gt_boxes) == 0:
        return []
    ious = box_iou(prediction["boxes"], gt_boxes)
    best_iou, best_gt = ious.max(dim=1)
    matches = []
    for i in range(len(best_iou)):
        g = int(best_gt[i])
        iou = float(best_iou[i])
        matches.append({
            "pred": i, "gt": g, "iou": iou,
            "correct": iou >= iou_threshold and int(prediction["labels"][i]) == int(gt_labels[g]),
        })
    return matches
