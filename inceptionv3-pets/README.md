# Assignment 4: Inception-v3 from scratch

Inception-v3 written layer by layer in PyTorch, with a PyTorch Lightning
training and reporting harness, trained from random initialisation on a small
pet facial expression dataset (4 classes).

**Origin and credits.** This folder holds my parts of assignment 4 of CSE 358
Computer Vision (May 2025), a team assignment by Ibrahim Mohamed (me), Ahmed
Reda ([@reda1609](https://github.com/reda1609)) and Hattan Yossri
([@R4DIOAKTIV](https://github.com/R4DIOAKTIV)). The original repository, with
all five architectures the team implemented, is
[reda1609/Pets-Expression-Classification](https://github.com/reda1609/Pets-Expression-Classification);
its commits are Ahmed's and mine. Ahmed wrote
the VGG16, ResNet50, MobileNetV1 and DenseNet121 models, most of the original
test script, and the augmentation recipe that `inception/data.py` still uses.
I wrote the Inception-v3 model and the Lightning training and reporting
harness; those are what this folder contains, cleaned up.

## What is in here

| Path | What it does |
|---|---|
| `inception/model.py` | Inception-v3: stem, Inception-A/B/C blocks, two grid reductions, classifier |
| `inception/lightning_module.py` | LightningModule: cross-entropy, Adam, accuracy and macro precision/recall/F1 |
| `inception/data.py` | ImageFolder loading at 299x299 and the offline augmentation step |
| `inception/reports.py` | Confusion matrix, per-class report, per-epoch metric curves |
| `train.py` | Entry point: train, early-stop, re-validate the best checkpoint, write reports |
| `evaluate.py` | Evaluate a checkpoint on the held-out test split |
| `scripts/download_data.py` | Fetch the dataset from Kaggle (images are not stored here) |
| `scripts/print_shapes.py` | Print the feature-map shape after each stage |
| `tests/` | pytest tests for the model, data and report code |

## The model

The network follows Szegedy et al., [Rethinking the Inception Architecture
for Computer Vision](https://arxiv.org/abs/1512.00567) (CVPR 2016). Layer
names follow torchvision's `Inception3` where the two agree, which makes the
two easy to compare. The main idea of v3 is to factorise large convolutions
into cheaper ones: a 5x5 becomes two stacked 3x3s (Inception-A), an nxn
becomes a 1xn followed by an nx1 (Inception-B, n = 7), and in Inception-C
the 1x3 and 3x1 run side by side and are concatenated to widen the output
at the 8x8 grid. Grid reductions shrink the feature map with parallel
stride-2 convolution and pooling branches instead of a single pooling layer.

`python scripts/print_shapes.py` gives, for one 299x299 RGB image:

| Stage | Output (channels x height x width) |
|---|---|
| stem | 192 x 35 x 35 |
| inceptionA_1 | 256 x 35 x 35 |
| inceptionA_2 | 288 x 35 x 35 |
| inceptionA_3 | 288 x 35 x 35 |
| grid_reduction_a | 768 x 17 x 17 |
| inceptionB_1 to inceptionB_4 | 768 x 17 x 17 |
| grid_reduction_b | 1280 x 8 x 8 |
| inceptionC_1 | 2048 x 8 x 8 |
| inceptionC_2 | 2048 x 8 x 8 |

Then global average pooling, dropout (off by default) and the classifier:
23,774,636 parameters for 4 classes. There is no auxiliary classifier.

**The Inception-C bug.** In the first version, the pooling branch of
Inception-C used `avg_pool2d(kernel_size=3, stride=2)` with no padding. That
shrinks the 8x8 input to 3x3, so its output could not be concatenated with
the other three 8x8 branches and the forward pass failed. The fix is
`stride=1, padding=1`, which keeps 8x8, as in the paper (commit `7bb1412` in
the original repository, which also added a missing `flatten` before the
classifier). `tests/test_model.py` has a regression test for it.

## Results

### December 2026 run (the code in this folder)

The cleaned-up harness was run once, end to end, on a laptop RTX 3060 (6 GB):
`python train.py --precision 16-mixed`, then `evaluate.py` on the best
checkpoint. Settings are the May 2025 ones (Adam, learning rate 0.001, batch
size 64, up to 25 epochs, early stopping on validation loss with patience 12,
checkpoint chosen on validation accuracy, 3 offline augmented copies per
training image, so 4000 training images), plus seed 0 and mixed precision so
batch size 64 fits in 6 GB. Training took about 14 minutes including the
test evaluation. The per-epoch metrics are in
[`docs/inceptionv3_2026_metrics.csv`](docs/inceptionv3_2026_metrics.csv).

| Measure | Value | Condition |
|---|---|---|
| Best validation accuracy | 0.444 (16 of 36) | epoch 14 of 20 |
| Validation macro F1 | 0.43 | same checkpoint |
| Test accuracy | 0.42 (16 of 38) | same checkpoint |
| Test macro F1 | 0.42 | same checkpoint |
| Training accuracy at the last epoch | 0.910 | epoch 19, on the augmented training set |

Training stopped after 20 epochs: validation loss was lowest at epoch 7 and
never improved in the next 12. Validation loss jumped to 49.7 at epoch 2 and
stayed noisy, and validation accuracy moved between 0.28 and 0.44 while
training accuracy climbed to 0.91: the same overfitting as in 2025.

![Metrics over epochs, December 2026 run](docs/inceptionv3_2026_curves.png)

![Test confusion matrix, best checkpoint](docs/inceptionv3_2026_test_confusion_matrix.png)

The test accuracy is higher than in 2025 (0.42 against 0.26) mainly because
this run evaluates the checkpoint with the best validation accuracy, while
the 2025 evaluation used the last epoch's weights. With 38 test images the
difference is 6 images, and both runs are a single seed, so it says little
about the model itself.

### May 2025 run (course submission)

These numbers come from the one training run made for the course, on a Kaggle
GPU notebook, with the code in this folder before the cleanup (the model
itself is unchanged).

Setup: images resized to 299x299; each training image saved once with 3
augmented copies (flip, rotation up to 15 degrees, brightness and contrast
jitter, occasional grayscale); Adam, learning rate 0.001, batch size 64, up to
25 epochs, early stopping on validation loss with patience 12, checkpoint
chosen on validation accuracy. The splits have 1000 training, 36 validation
and 38 test images, so one image is worth 2.8 and 2.6 percentage points on
validation and test.

| Measure | Value | Condition |
|---|---|---|
| Best validation accuracy | 0.444 (16 of 36) | epoch 7 of 13 |
| Training accuracy at the last epoch | 0.844 | epoch 12, on the augmented training set |
| Test accuracy | 0.26 (10 of 38) | last checkpoint (epoch 12), not the best one |
| Test macro F1 | 0.24 | same checkpoint |
| Chance level | 0.25 | 4 classes; always predicting the largest test class gives 0.29 |

Training stopped after 13 epochs because validation loss was lowest at epoch
0 and very noisy afterwards (it reached 21.5 at epoch 1). Training accuracy
kept rising while validation accuracy moved between 0.28 and 0.44, which is
what overfitting a 24 M parameter network to 1000 images looks like. In short: the architecture works, but this dataset is far too small to
train it from scratch, and the test result is at chance level.

![Metrics over epochs, May 2025 run](docs/inceptionv3_2025_metrics_over_epochs.png)

For context, here are all five from-scratch models from the same course run
(the other four are Ahmed Reda's implementations, in the original repository).
Validation is the best epoch on 36 images; test is on 38 images, with the
checkpoint noted.

| Model | Best validation accuracy | Test accuracy | Test checkpoint |
|---|---|---|---|
| ResNet50 | 0.472 (epoch 2) | 0.32 | best validation |
| InceptionV3 | 0.444 (epoch 7) | 0.26 | last epoch |
| MobileNetV1 | 0.444 (epoch 10) | 0.32 | last epoch |
| DenseNet121 | 0.417 (epoch 7) | 0.21 | last epoch |
| VGG16 | 0.306 (epoch 4) | 0.16 | last epoch |

The spread between the top four is one or two images, so the run does not
rank them; it shows that none of them learns much from this little data.

### Pretrained baseline (not from scratch)

As a comparison, the course run also trained a linear classifier on top of an
ImageNet-pretrained ResNet50 from torchvision, with every pretrained layer
frozen. Code: cells 16 to 23 of
[`kaggle_runs/cv-assignment-test.ipynb`](https://github.com/reda1609/Pets-Expression-Classification/blob/main/kaggle_runs/cv-assignment-test.ipynb)
in the original repository; it is not part of this folder.

Setup: 224x224 inputs with random resized crops and horizontal flips, ImageNet
normalisation, Adam with learning rate 0.001 on the new layer only, batch
size 64, 25 epochs, keeping the weights with the best validation accuracy.

| Measure | Value | Condition |
|---|---|---|
| Best validation accuracy | 0.528 (19 of 36) | over 25 epochs |
| Test accuracy | 0.53 (20 of 38) | weights with the best validation accuracy |
| Test macro F1 | 0.43 | "Other" class: 0 of 6 correct |

With 38 test images, 0.53 against 0.26 to 0.32 for the from-scratch models is
a gap of about 8 to 10 images: suggestive, not a precise measurement. It
agrees with what one would expect: features learned on ImageNet transfer to
this task far better than anything a 24 M parameter network can learn from
1000 images.

## Run it

Python 3.10 or newer. Install PyTorch for your platform first
(https://pytorch.org), then from this folder:

```
pip install -r ../requirements.txt
pip install -r ../requirements-dev.txt  # pytest and the Kaggle CLI
python scripts/download_data.py         # needs ~/.kaggle/kaggle.json
python train.py
python evaluate.py --checkpoint runs/checkpoints/InceptionV3/<best>.ckpt
```

`train.py --help` lists the options; the defaults are the May 2025 settings,
with seeding added. On a 6 GB GPU add `--precision 16-mixed` to fit batch
size 64. Data loading runs in the main process by default (`--num_workers
0`): with several worker processes, each loads its own copy of PyTorch, which
ran a 16 GB laptop out of memory. Outputs go to `runs/`.

Tests (CPU is enough, about 40 s):

```
python -m pytest
```

## Data

[Pet's Facial Expression Image Dataset](https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset)
by Ansh Tanwar, licensed CC BY 4.0: about 1000 face images of dogs, cats,
rabbits, hamsters, sheep, horses and birds, in four classes (Angry, Other,
Sad, happy) with train, valid and test folders. The dataset page does not say
where the images were collected from, so this folder downloads them
instead of redistributing them.

## Known limitations

- **Too little data for the model.** 1000 training images cannot train
  24 M parameters from scratch, and with 36 validation and 38 test images,
  differences of a few points between runs or models are within noise.
- **Augmentation is done once, offline.** Every epoch sees the same three
  augmented copies of each image, which regularises much less than random
  augmentation applied on the fly.
- **Input normalisation is borrowed incorrectly.** `transform_input` copies
  torchvision's conversion from ImageNet-normalised input to the [-1, 1]
  range, but here it receives plain [0, 1] tensors, so the values land in
  roughly [-0.2, 0.45] instead. Batch normalisation after the first
  convolution softens the effect, but it is not what was intended.
- **Two differences from the reference architecture.** Grid reduction A has
  an extra 1x1 convolution (288 to 288 channels) before its stride-2 3x3,
  which neither the paper nor torchvision has. The classifier is two linear
  layers (2048 to 1000 to 4) with nothing between them, which is no more
  expressive than one linear layer and adds about 2 M parameters.
- **The paper's training recipe is not used:** no auxiliary classifier, label
  smoothing or RMSProp.
- **One run per setting.** Each result above is a single seed; with 36
  validation and 38 test images, run-to-run variation is likely to be several
  images.

## License

MIT for the code in this folder, see [LICENSE](../LICENSE). The dataset is
not included and keeps its own CC BY 4.0 licence.
