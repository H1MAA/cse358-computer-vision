# Final assignment: comparing pretrained object detectors on COCO

Runs three pretrained detectors, Faster R-CNN, YOLOv8m and RF-DETR, on the
5,000 images of COCO val2017 and compares them with one evaluation path
(COCO-style mAP from torchmetrics) and example figures of their best and
worst detections. The final assignment of CSE 358 Computer Vision (June 2025).
No model is trained here; the assignment was about evaluating and analysing
existing detectors.

**Origin and credits.** A team assignment. The original repository is
[H1MAA/Object-Detection-Analysis](https://github.com/H1MAA/Object-Detection-Analysis),
made with Ahmed Reda ([@reda1609](https://github.com/reda1609)) and Hattan
Yossri ([@R4DIOAKTIV](https://github.com/R4DIOAKTIV)). I started the notebook:
COCO loading and visualisation, the mAP and IoU metric code, the search for
success and failure cases, and the mapping between YOLO's 80 classes and
COCO's category ids. Ahmed turned the evaluation into a reusable evaluator
class and added RF-DETR and a Pascal VOC dataset; Hattan wrote a dataset
download script and ran the final notebook on Kaggle. This folder is a
rewrite of that code (see "What changed" below).

| Path | What it does |
|---|---|
| `detection/data.py` | COCO val2017 loading; COCO annotations to box, label and crowd tensors |
| `detection/models.py` | Faster R-CNN (torchvision), YOLOv8m (Ultralytics) and RF-DETR (Roboflow) behind one `predict` interface, all returning COCO category ids |
| `detection/metrics.py` | mAP, mAP@0.5, mAP@0.75 and by object size (torchmetrics); matching each detection to a ground-truth box |
| `detection/figures.py` | Figures of the most confident correct and wrong detections |
| `evaluate.py` | Entry point: one model over COCO val2017, writes `metrics.json` and `examples.png` |
| `scripts/download_coco_val.py` | Fetches COCO val2017 images and annotations (about 1 GB, not stored here) |
| `tests/` | pytest tests for target conversion, class mapping, the metric and matching |

## The models

- **Faster R-CNN** (ResNet-50 FPN, torchvision `COCO_V1` weights): two-stage.
  A region proposal network suggests object boxes, then a second head
  classifies each box and refines it.
- **YOLOv8m** (Ultralytics): one-stage. One network predicts boxes and
  classes in a single pass over a grid of locations.
- **RF-DETR base** (Roboflow): a transformer detector. A fixed set of learned
  queries each predicts at most one object, so there are no anchor boxes and
  no non-maximum suppression step.

**mAP** is the area under the precision-recall curve for each class,
averaged over the 80 classes and over IoU thresholds from 0.50 to 0.95 (a
detection counts only if its box overlaps a ground-truth box of the same
class by at least that IoU). mAP@0.5 uses only the loosest threshold.

## Results (June 2025 run)

The numbers stored in the course notebook, from one Kaggle GPU run over all
5,000 COCO val2017 images:

| Model | mAP (0.50:0.95) | mAP@0.5 | mAP@0.75 |
|---|---|---|---|
| Faster R-CNN R50-FPN | 0.363 | 0.575 | 0.391 |
| YOLOv8m | 0.405 | 0.525 | 0.442 |
| RF-DETR base | 0.424 | 0.541 | 0.466 |

These numbers do not compare the models fairly, for two reasons found while
cleaning up the code:

- **Different confidence thresholds.** Each model kept its own default cut-off:
  0.05 for Faster R-CNN, 0.25 for YOLOv8m and the RF-DETR `predict()`
  default. mAP rewards keeping low-confidence detections, so the higher
  cut-offs lower YOLOv8m's and RF-DETR's scores. Faster R-CNN's 0.363 is
  close to torchvision's published 0.370 for these weights; YOLOv8m's 0.405 is
  well below Ultralytics' published 0.502.
- **Swapped colour channels for YOLOv8m.** Ultralytics reads numpy images as
  BGR, but the notebook passed RGB arrays.

The notebook also reported the same three models on Pascal VOC 2012. Those
numbers are not used here: the VOC data loader was built from the COCO
dataset by mistake, so the "VOC" scores are COCO scores computed a second
time (the YOLOv8m and RF-DETR values are identical to the COCO ones). VOC's
20 classes would also need mapping to COCO's ids, which the code did not do.

![2025 example detections](docs/examples_2025.png)

The 2025 example figure ranks detections by IoU alone. Most of its
"failures" (right) are detections that overlap no labelled box at all, such
as the bear's paw: often a real object, or part of one, that has no
ground-truth label, rather than a mistake. The rewrite only counts a
detection as correct when the class also matches, and shows the most
confident correct and wrong detections instead.

## Run it

From this folder, with the shared requirements installed
(`pip install -r ../requirements.txt`, which includes Ultralytics, RF-DETR
and pycocotools):

```
python scripts/download_coco_val.py
python evaluate.py --model faster_rcnn
python evaluate.py --model yolov8m
python evaluate.py --model rf_detr
python -m pytest tests
```

All models use `--score_threshold 0.001` by default, the usual setting for
mAP evaluation. `--max_images 500` runs on a subset for a quick check.

## What changed from the course version

- One loader per dataset, so evaluation always reads the dataset it names
  (a test guards against the VOC mix-up).
- The same low confidence threshold for all three models.
- Images are passed to YOLOv8m as BGR, as Ultralytics expects.
- Crowd regions are flagged and ignored by the metric, as in the official
  COCO evaluation; the course version treated them as ordinary objects.
- Correct and wrong example detections require the class to match, not only
  the box.
- Only the 16 example images are kept in memory, not all 5,000.
- A command-line script instead of a notebook; Pascal VOC dropped.

## Known limitations

- **The rewrite has not been run on COCO yet.** The table above is the 2025
  notebook's output; the tests cover the data conversion, class mapping,
  metric and matching on small synthetic cases.
- **No per-class or speed analysis**, and one run per model.

## Data

[COCO](https://cocodataset.org/) val2017: annotations under CC BY 4.0; the
images come from Flickr under their own licences
([terms of use](https://cocodataset.org/#termsofuse)). The download script
fetches them; only the small example figure is stored here.
