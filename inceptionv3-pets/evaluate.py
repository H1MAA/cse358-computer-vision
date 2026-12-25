"""Evaluate a trained checkpoint on the held-out test split.

Usage:

    python evaluate.py --checkpoint runs/checkpoints/InceptionV3/<file>.ckpt

Writes a confusion matrix PNG and a per-class report to --out_dir.
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from inception import InceptionV3
from inception.data import load_split
from inception.lightning_module import ImageClassifier
from inception.reports import write_reports


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", default=os.path.join("data", "pets", "Master Folder"))
    p.add_argument("--split", default="test")
    p.add_argument("--out_dir", default=os.path.join("runs", "evaluation"))
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    dataset = load_split(args.data_dir, args.split)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module = ImageClassifier.load_from_checkpoint(
        args.checkpoint, model=InceptionV3(num_classes=len(dataset.classes)), map_location=device,
    )
    module.eval().to(device)

    targets, preds = [], []
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=args.batch_size):
            preds.append(module(x.to(device)).argmax(dim=1).cpu().numpy())
            targets.append(y.numpy())
    targets, preds = np.concatenate(targets), np.concatenate(preds)

    name = f"InceptionV3_{args.split}"
    report = write_reports(targets, preds, dataset.classes, args.out_dir, name)
    print(f"{len(dataset)} {args.split} images, accuracy {np.mean(targets == preds):.3f}\n{report}")


if __name__ == "__main__":
    main()
