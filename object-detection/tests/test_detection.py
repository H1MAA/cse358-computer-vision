import torch
from torch.utils.data import Dataset

from detection.data import collate, make_loader, to_target
from detection.metrics import match_detections, mean_average_precision
from detection.models import COCO_80_TO_91, yolo_to_coco_ids


def test_to_target_converts_xywh_and_keeps_crowd_flag():
    t = to_target([{"bbox": [10, 20, 30, 40], "category_id": 18, "iscrowd": 0},
                   {"bbox": [0, 0, 5, 5], "category_id": 1, "iscrowd": 1}])
    assert t["boxes"].tolist() == [[10, 20, 40, 60], [0, 0, 5, 5]]
    assert t["labels"].tolist() == [18, 1]
    assert t["iscrowd"].tolist() == [0, 1]


def test_to_target_handles_images_without_objects():
    t = to_target([])
    assert t["boxes"].shape == (0, 4) and len(t["labels"]) == 0


def test_yolo_class_indices_map_to_coco_ids():
    assert len(COCO_80_TO_91) == 80 and len(set(COCO_80_TO_91)) == 80
    assert yolo_to_coco_ids([0, 11, 79]).tolist() == [1, 13, 90]


def test_perfect_predictions_give_map_one():
    target = to_target([{"bbox": [10, 10, 50, 50], "category_id": 3},
                        {"bbox": [100, 80, 40, 60], "category_id": 18}])
    pred = {"boxes": target["boxes"].clone(), "scores": torch.tensor([0.9, 0.8]),
            "labels": target["labels"].clone()}
    m = mean_average_precision([pred], [target])
    assert abs(m["map"] - 1.0) < 1e-6 and abs(m["map_50"] - 1.0) < 1e-6


def test_wrong_class_gives_map_zero():
    target = to_target([{"bbox": [10, 10, 50, 50], "category_id": 3}])
    pred = {"boxes": target["boxes"].clone(), "scores": torch.tensor([0.9]), "labels": torch.tensor([4])}
    assert mean_average_precision([pred], [target])["map"] <= 0.0


def test_crowd_regions_are_ignored():
    # Predicting only the real object should score 1.0 even though a crowd box is unmatched.
    target = to_target([{"bbox": [10, 10, 50, 50], "category_id": 1, "iscrowd": 0},
                        {"bbox": [200, 200, 80, 80], "category_id": 1, "iscrowd": 1}])
    pred = {"boxes": target["boxes"][:1].clone(), "scores": torch.tensor([0.9]), "labels": torch.tensor([1])}
    assert abs(mean_average_precision([pred], [target])["map"] - 1.0) < 1e-6


def test_match_detections_checks_class_and_iou():
    target = to_target([{"bbox": [0, 0, 100, 100], "category_id": 1}])
    pred = {"boxes": torch.tensor([[0., 0., 100., 100.], [0., 0., 100., 100.], [0., 0., 20., 20.]]),
            "scores": torch.tensor([0.9, 0.8, 0.7]), "labels": torch.tensor([1, 2, 1])}
    m = match_detections(pred, target)
    assert [x["correct"] for x in m] == [True, False, False]  # right, wrong class, low IoU
    assert abs(m[2]["iou"] - 0.04) < 1e-6


class Tagged(Dataset):
    def __init__(self, tag, n):
        self.tag, self.n = tag, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.zeros(3, 4, 4), [{"bbox": [0, 0, 1, 1], "category_id": self.tag}]


def test_loader_reads_the_dataset_it_is_given():
    """Regression test for the 2025 notebook, whose VOC loader read the COCO dataset."""
    loaders = {name: make_loader(Tagged(tag, 10), batch_size=4) for name, tag in (("coco", 1), ("voc", 2))}
    for name, tag in (("coco", 1), ("voc", 2)):
        labels = {int(t["labels"][0]) for _, targets in loaders[name] for t in targets}
        assert labels == {tag}
    assert len(make_loader(Tagged(1, 10), batch_size=4, max_images=6).dataset) == 6
    images, targets = collate([Tagged(1, 1)[0]])
    assert images[0].shape == (3, 4, 4) and targets[0]["labels"].tolist() == [1]
