"""Print the feature-map shape after each stage for a 299x299 input."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inception import InceptionV3  # noqa: E402

STAGES = ["stem", "inceptionA_1", "inceptionA_2", "inceptionA_3", "grid_reduction_a",
          "inceptionB_1", "inceptionB_2", "inceptionB_3", "inceptionB_4", "grid_reduction_b",
          "inceptionC_1", "inceptionC_2"]


def stage_shapes(model, x):
    shapes = []
    x = model.transform_input(x)
    for name in STAGES:
        x = getattr(model, name)(x)
        shapes.append((name, tuple(x.shape[1:])))
    return shapes


def main():
    model = InceptionV3(num_classes=4).eval()
    with torch.no_grad():
        shapes = stage_shapes(model, torch.zeros(1, 3, 299, 299))
    print("| Stage | Output (channels, height, width) |")
    print("|---|---|")
    for name, shape in shapes:
        print(f"| {name} | {shape[0]} x {shape[1]} x {shape[2]} |")
    params = sum(p.numel() for p in model.parameters())
    print(f"\nParameters: {params:,} (4 classes)")


if __name__ == "__main__":
    main()
