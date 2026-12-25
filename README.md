# CSE 358 Computer Vision: course projects

Three of my assignments from CSE 358 Computer Vision at Alexandria University,
Faculty of Engineering, Computer and Systems Department (spring
2025), cleaned up with tests, figures and documentation. All three were
done by the same team of three: Ibrahim Mohamed (me), Ahmed Reda
([@reda1609](https://github.com/reda1609)) and Hattan Yossri
([@R4DIOAKTIV](https://github.com/R4DIOAKTIV)). Each folder says who wrote
what, as far as the original repositories show it, and links the original
team repository.

| Folder | Assignment | What it is |
|---|---|---|
| [`lane-detection/`](lane-detection/) | 1, part II (Feb to Mar 2025) | Road lane detection with a Hough transform written from scratch in NumPy |
| [`inceptionv3-pets/`](inceptionv3-pets/) | 4 (May 2025) | Inception-v3 written layer by layer, with a PyTorch Lightning training and reporting harness, on a 4-class pet expression dataset |
| [`object-detection/`](object-detection/) | Final (June 2025) | Comparing pretrained Faster R-CNN, YOLOv8m and RF-DETR on COCO val2017 with one evaluation path |

Headline results, with their conditions (details in each folder):

- **Lane detection:** finds the lane lines on straight, well-marked roads
  (two of five test photos fully, two partly) and fails on a paved street;
  the vectorised Hough accumulator matches a plain per-pixel loop exactly and
  runs about 14 times faster on a synthetic test scene.
- **Inception-v3**, trained from scratch on 1000 images (4000 with offline
  augmentation): best validation accuracy 0.444 (16 of 36 images) in both the
  2025 course run and a 2026 rerun of the cleaned code; test accuracy 0.42
  (16 of 38) for the 2026 run's best checkpoint and 0.26 for the 2025 run's
  last checkpoint, against a chance level of 0.25. A frozen ImageNet ResNet50
  with a new final layer reached 0.53 on the same 38 test images.
- **Object detection** (stored 2025 results on the 5,000 COCO val2017
  images): mAP 0.363 for Faster R-CNN, 0.405 for YOLOv8m and 0.424 for
  RF-DETR, with each model at its own default confidence threshold, which
  makes the comparison unfair; the folder README explains this and the
  rewrite that fixes it.

## Setup

Python 3.10 or newer. Install PyTorch for your platform first
(https://pytorch.org), then:

```
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m pytest            # runs the tests of both folders (CPU, under a minute)
```

Each folder has its own README with how to run it.

## License

MIT for the code in this repository, see [LICENSE](LICENSE). Parts are based
on teammates' work in the original repositories, credited in each folder.
Datasets are downloaded at run time and are not included.
