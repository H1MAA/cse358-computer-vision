"""COCO val2017 loading and target conversion."""
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CocoDetection


def coco_val(data_dir):
    """CocoDetection over <data_dir>/val2017 with instances_val2017.json."""
    return CocoDetection(
        root=os.path.join(data_dir, "val2017"),
        annFile=os.path.join(data_dir, "annotations", "instances_val2017.json"),
        transform=transforms.ToTensor(),
    )


def to_target(annotations):
    """COCO annotations of one image -> dict(boxes xyxy, labels, iscrowd).

    Labels are COCO category ids (1 to 90, with gaps). Crowd regions are kept
    and flagged so the metric can ignore them, as the official COCO
    evaluation does.
    """
    boxes, labels, crowd = [], [], []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        boxes.append([x, y, x + w, y + h])
        labels.append(int(ann["category_id"]))
        crowd.append(int(ann.get("iscrowd", 0)))
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "iscrowd": torch.tensor(crowd, dtype=torch.int64),
    }


def collate(batch):
    images, targets = zip(*batch)
    return list(images), [to_target(t) for t in targets]


def make_loader(dataset, batch_size=8, max_images=None):
    """Loader over `dataset` (or its first `max_images` items), in a fixed order.

    Keep one loader per dataset: the 2025 notebook built its "Pascal VOC"
    loader from the COCO dataset by mistake.
    """
    if max_images is not None:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
