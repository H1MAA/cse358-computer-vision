"""Run reports: confusion matrix, per-class report and metric curves.

Kept free of Lightning so it can be tested and reused by evaluate.py.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

CURVE_METRICS = [
    "train_loss", "val_loss",
    "train_accuracy", "val_accuracy",
    "val_precision", "val_recall", "val_f1",
]


def save_confusion_matrix(targets, preds, class_names, path, title):
    """Plot and save a confusion matrix; returns the matrix."""
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            colour = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color=colour)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return cm


def save_classification_report(targets, preds, class_names, path):
    report = classification_report(
        targets, preds, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0,
    )
    with open(path, "w") as f:
        f.write(report)
    return report


def epoch_curves(metrics_csv):
    """One row per epoch from a Lightning CSVLogger metrics.csv.

    Lightning writes train and validation metrics on separate rows, so each
    metric is averaged per epoch over the rows where it is present.
    """
    df = pd.read_csv(metrics_csv)
    # A metric logged both per step and per epoch appears as "<name>_epoch";
    # one logged only per epoch appears as "<name>". Use the epoch value.
    columns = {}
    for name in CURVE_METRICS:
        for column in (f"{name}_epoch", name):
            if column in df.columns:
                columns[name] = column
                break
    per_epoch = df.groupby("epoch")[list(columns.values())].mean()
    per_epoch.columns = list(columns.keys())
    per_epoch = per_epoch.dropna(how="all")
    # A trainer.validate() call after fit() is logged one epoch past the last
    # training epoch; it is not part of the training curves.
    train_cols = [c for c in per_epoch.columns if c.startswith("train_")]
    if train_cols:
        last_train_epoch = per_epoch[train_cols].dropna(how="all").index.max()
        per_epoch = per_epoch.loc[:last_train_epoch]
    return per_epoch


def save_curves(metrics_csv, path, title):
    """Plot every available epoch-level metric on a grid and save it."""
    curves = epoch_curves(metrics_csv)
    n = len(curves.columns)
    cols = 3
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)
    for ax, name in zip(axes.flat, curves.columns):
        series = curves[name].dropna()
        ax.plot(series.index, series.values, marker="o")
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("epoch")
        ax.grid(True)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return curves


def write_reports(targets, preds, class_names, out_dir, name):
    """Confusion matrix PNG and classification report TXT for one evaluation."""
    os.makedirs(out_dir, exist_ok=True)
    save_confusion_matrix(targets, preds, class_names,
                          os.path.join(out_dir, f"{name}_confusion_matrix.png"), name)
    return save_classification_report(targets, preds, class_names,
                                      os.path.join(out_dir, f"{name}_classification_report.txt"))
