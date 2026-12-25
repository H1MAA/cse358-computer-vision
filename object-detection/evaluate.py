"""Evaluate a pretrained detector on COCO val2017.

Usage:

    python evaluate.py --model faster_rcnn            # or yolov8m, rf_detr
    python evaluate.py --model yolov8m --max_images 500

Writes runs/<model>/metrics.json and runs/<model>/examples.png (the 8
most confident correct detections and the 8 most confident wrong ones).
All models use the same --score_threshold (default 0.001), so that no model's
mAP is cut short by a higher default confidence threshold.
"""
import argparse
import json
import os
import time

import torch

from detection.data import coco_val, make_loader
from detection.figures import draw_examples
from detection.metrics import match_detections, mean_average_precision
from detection.models import BUILDERS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(BUILDERS), required=True)
    p.add_argument("--data_dir", default=os.path.join("data", "coco"))
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--score_threshold", type=float, default=0.001)
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = coco_val(args.data_dir)
    class_names = {c["id"]: c["name"] for c in dataset.coco.loadCats(dataset.coco.getCatIds())}
    loader = make_loader(dataset, args.batch_size, args.max_images)
    predict = BUILDERS[args.model](device, args.score_threshold)

    predictions, targets, good, bad = [], [], [], []
    start = time.time()
    for images, batch_targets in loader:
        batch_preds = predict(images)
        for img, pred, target in zip(images, batch_preds, batch_targets):
            predictions.append(pred)
            targets.append(target)
            for m in match_detections(pred, target):
                score = float(pred["scores"][m["pred"]])
                if score < 0.5:
                    continue
                entry = (score, img, pred["boxes"][m["pred"]], pred["labels"][m["pred"]],
                         target["boxes"][target["iscrowd"] == 0][m["gt"]],
                         target["labels"][target["iscrowd"] == 0][m["gt"]], m["iou"])
                (good if m["correct"] else bad).append(entry)
            # Keep only the strongest examples so memory stays small.
            good = sorted(good, key=lambda e: -e[0])[:8]
            bad = sorted(bad, key=lambda e: -e[0])[:8]
    seconds = time.time() - start

    metrics = mean_average_precision(predictions, targets)
    metrics.update(model=args.model, images=len(predictions), score_threshold=args.score_threshold,
                   seconds=round(seconds, 1), device=str(device))
    out = os.path.join(args.out_dir, args.model)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    draw_examples([e[1:] for e in good] + [e[1:] for e in bad], os.path.join(out, "examples.png"),
                  f"{args.model}: most confident correct (top rows) and wrong (bottom rows)", class_names)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
