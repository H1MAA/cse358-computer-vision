# CSE 358 Computer Vision: course projects

Two of my assignments from CSE 358 Computer Vision at Alexandria University,
Faculty of Engineering, Computer and Systems Department (spring
2025), cleaned up with tests, figures and documentation. Both were team
assignments; each folder says who wrote what and links the original team
repository.

| Folder | Assignment | What it is | Team |
|---|---|---|---|
| [`lane-detection/`](lane-detection/) | 1, part II (Feb to Mar 2025) | Road lane detection with a Hough transform written from scratch in NumPy | with Hattan Yossri ([@R4DIOAKTIV](https://github.com/R4DIOAKTIV)) |
| [`inceptionv3-pets/`](inceptionv3-pets/) | 4 (May 2025) | Inception-v3 written layer by layer, with a PyTorch Lightning training and reporting harness, on a 4-class pet expression dataset | with Ahmed Reda ([@reda1609](https://github.com/reda1609)) |

Headline results, with their conditions (details in each folder):

- **Lane detection:** finds the two edge lines and the dashed centre line of
  a synthetic 640x480 road scene; the vectorised Hough accumulator matches a
  plain per-pixel loop exactly and runs about 14 times faster on that scene.
- **Inception-v3:** 0.444 best validation accuracy (16 of 36 images) and 0.26
  test accuracy (38 images, chance level 0.25) when trained from scratch on
  1000 images. A frozen ImageNet ResNet50 with a new final layer reached 0.53
  on the same 38 test images.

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
