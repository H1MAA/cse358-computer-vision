"""Train the from-scratch Inception-v3 on the Pets Facial Expression dataset.

Usage (defaults match the 2025 run described in the README):

    python train.py --data_dir data/pets/"Master Folder" --out_dir runs

Writes, under <out_dir>/logs/InceptionV3/version_N/: metrics.csv,
TensorBoard events, epoch curves, and a confusion matrix plus per-class
report for the best checkpoint on the validation split. Checkpoints go to
<out_dir>/checkpoints/InceptionV3/.
"""
import argparse
import os

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from torch.utils.data import DataLoader

from inception import InceptionV3
from inception.data import load_split, materialise_augmentations
from inception.lightning_module import ImageClassifier
from inception.reports import save_curves, write_reports

MODEL_NAME = "InceptionV3"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=os.path.join("data", "pets", "Master Folder"))
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=12, help="early stopping patience on val_loss")
    p.add_argument("--augment_copies", type=int, default=3,
                   help="augmented copies written per training image; 0 trains on the originals")
    p.add_argument("--num_workers", type=int, default=0,
                   help="DataLoader worker processes; each loads its own copy of torch, so keep low on small-RAM machines")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", default="32-true",
                   help='Lightning precision, e.g. "16-mixed" to fit batch 64 on a 6 GB GPU')
    return p.parse_args()


def main():
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    train_dir = os.path.join(args.data_dir, "train")
    if args.augment_copies > 0:
        train_dir = materialise_augmentations(
            train_dir, os.path.join(args.out_dir, "augmented_train"),
            copies_per_image=args.augment_copies, seed=args.seed,
        )
        train_root, train_split = os.path.split(train_dir)
    else:
        train_root, train_split = args.data_dir, "train"

    train_set = load_split(train_root, train_split)
    val_set = load_split(args.data_dir, "valid")
    class_names = train_set.classes
    print(f"{len(train_set)} training images, {len(val_set)} validation images, classes {class_names}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.num_workers)

    module = ImageClassifier(InceptionV3(num_classes=len(class_names)), lr=args.lr,
                             num_classes=len(class_names))

    # Read the next free version from a throwaway logger so the CSV and
    # TensorBoard loggers write into the same version_N directory.
    log_root = os.path.join(args.out_dir, "logs")
    version = CSVLogger(log_root, name=MODEL_NAME).version
    loggers = [
        CSVLogger(log_root, name=MODEL_NAME, version=version),
        TensorBoardLogger(log_root, name=MODEL_NAME, version=version, sub_dir="tensorboard"),
    ]
    checkpoint = ModelCheckpoint(
        dirpath=os.path.join(args.out_dir, "checkpoints", MODEL_NAME),
        filename=MODEL_NAME + "_{epoch:02d}_{val_accuracy:.3f}",
        monitor="val_accuracy", mode="max", save_top_k=1, save_last=True,
    )
    callbacks = [
        EarlyStopping(monitor="val_loss", mode="min", patience=args.patience),
        checkpoint,
        LearningRateMonitor(logging_interval="epoch"),
    ]
    trainer = L.Trainer(max_epochs=args.max_epochs, callbacks=callbacks, logger=loggers,
                        log_every_n_steps=10, num_sanity_val_steps=0, precision=args.precision)
    trainer.fit(module, train_loader, val_loader)

    # Re-run validation with the best checkpoint so the report describes one
    # model, not predictions pooled over every epoch.
    trainer.validate(module, val_loader, ckpt_path="best")
    run_dir = loggers[0].log_dir
    targets, preds = module.collected_validation()
    report = write_reports(targets, preds, class_names, run_dir, f"{MODEL_NAME}_best_valid")
    save_curves(os.path.join(run_dir, "metrics.csv"),
                os.path.join(run_dir, f"{MODEL_NAME}_curves.png"), f"{MODEL_NAME}, run {version}")
    print(f"Best checkpoint: {checkpoint.best_model_path}\n{report}")


if __name__ == "__main__":
    main()
