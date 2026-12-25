"""Three pretrained COCO detectors behind one interface.

Each builder returns predict(images) -> list of dict(boxes xyxy, scores,
labels) with labels as COCO category ids, for a list of [0, 1] CHW tensors.
The same `score_threshold` is applied to every model, so the mAP comparison
is not skewed by different default confidence cut-offs.
"""
import numpy as np
import torch

# COCO category ids in the order of the 80 contiguous classes used by YOLO.
COCO_80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]


def yolo_to_coco_ids(class_indices):
    """Map YOLO's contiguous class indices (0 to 79) to COCO category ids."""
    lookup = torch.tensor(COCO_80_TO_91, dtype=torch.int64)
    return lookup[torch.as_tensor(class_indices, dtype=torch.int64)]


def faster_rcnn(device, score_threshold):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                                    box_score_thresh=score_threshold).to(device).eval()

    @torch.no_grad()
    def predict(images):
        outputs = model([img.to(device) for img in images])
        return [{k: o[k].cpu() for k in ("boxes", "scores", "labels")} for o in outputs]

    return predict


def yolov8(device, score_threshold, weights="yolov8m.pt"):
    from ultralytics import YOLO

    model = YOLO(weights)

    def predict(images):
        arrays = [(img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1] for img in images]
        results = model.predict(arrays, conf=score_threshold, device=device, verbose=False)
        return [{
            "boxes": r.boxes.xyxy.cpu(),
            "scores": r.boxes.conf.cpu(),
            "labels": yolo_to_coco_ids(r.boxes.cls.cpu().int()),
        } for r in results]

    return predict


def rf_detr(device, score_threshold):
    from rfdetr import RFDETRBase

    model = RFDETRBase(device=str(device))

    def predict(images):
        detections = model.predict(list(images), threshold=score_threshold)
        if not isinstance(detections, list):
            detections = [detections]
        return [{
            "boxes": torch.as_tensor(d.xyxy, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.as_tensor(d.confidence, dtype=torch.float32),
            "labels": torch.as_tensor(d.class_id, dtype=torch.int64),
        } for d in detections]

    return predict


BUILDERS = {"faster_rcnn": faster_rcnn, "yolov8m": yolov8, "rf_detr": rf_detr}
