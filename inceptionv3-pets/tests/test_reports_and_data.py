import os

import numpy as np
import pandas as pd
from PIL import Image

from inception.data import load_split, materialise_augmentations
from inception.reports import epoch_curves, save_curves, write_reports

CLASSES = ["Angry", "Other", "Sad", "happy"]


def make_image_folder(root, n_per_class=2, size=(40, 30)):
    rng = np.random.default_rng(0)
    for name in CLASSES:
        os.makedirs(os.path.join(root, name), exist_ok=True)
        for i in range(n_per_class):
            pixels = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
            Image.fromarray(pixels).save(os.path.join(root, name, f"{i}.jpg"))


def test_load_split_resizes_to_299(tmp_path):
    make_image_folder(tmp_path / "valid")
    ds = load_split(str(tmp_path), "valid")
    x, y = ds[0]
    assert ds.classes == CLASSES
    assert x.shape == (3, 299, 299)
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_materialise_augmentations_writes_original_plus_copies(tmp_path):
    make_image_folder(tmp_path / "train", n_per_class=2)
    out = materialise_augmentations(str(tmp_path / "train"), str(tmp_path / "aug"), copies_per_image=3)
    for name in CLASSES:
        files = os.listdir(os.path.join(out, name))
        assert len(files) == 2 * (1 + 3)
        assert sum(f.startswith("orig_") for f in files) == 2


def test_write_reports(tmp_path):
    targets = np.array([0, 0, 1, 2, 3, 3])
    preds = np.array([0, 1, 1, 2, 3, 0])
    report = write_reports(targets, preds, CLASSES, str(tmp_path), "demo")
    assert "Angry" in report and "accuracy" in report
    assert (tmp_path / "demo_confusion_matrix.png").exists()
    assert (tmp_path / "demo_classification_report.txt").exists()


def test_epoch_curves_merge_train_and_val_rows(tmp_path):
    # Lightning's CSVLogger writes train and validation metrics on separate rows;
    # train metrics logged per step and per epoch get an "_epoch" suffix,
    # validation metrics logged only per epoch do not.
    rows = [
        {"epoch": 0, "step": 9, "train_loss_epoch": 1.5, "train_accuracy_epoch": 0.3},
        {"epoch": 0, "step": 9, "val_loss": 1.4, "val_accuracy": 0.35},
        {"epoch": 1, "step": 19, "train_loss_epoch": 1.2, "train_accuracy_epoch": 0.4},
        {"epoch": 1, "step": 19, "val_loss": 1.3, "val_accuracy": 0.40},
        {"epoch": 2, "step": 19, "val_loss": 1.3, "val_accuracy": 0.40},  # validate() after fit
    ]
    csv = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    curves = epoch_curves(str(csv))
    assert list(curves.index) == [0, 1]
    assert curves.loc[1, "val_accuracy"] == 0.40
    assert curves.loc[0, "train_loss"] == 1.5
    save_curves(str(csv), str(tmp_path / "curves.png"), "demo")
    assert (tmp_path / "curves.png").exists()
