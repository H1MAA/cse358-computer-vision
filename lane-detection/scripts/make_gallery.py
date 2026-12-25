"""Run the pipeline on every image in images/ and save the README figures.

Usage: python scripts/make_gallery.py
Writes docs/road_1_steps.png (every stage for the first image) and
docs/real_roads.png (the detected lines on all images, one panel each).
"""
import glob
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from lanes import detect_lanes  # noqa: E402
from lanes.figures import save_steps  # noqa: E402

CAPTIONS = {
    "road_1.jpg": "straight rural road: both edge lines",
    "road_2.jpg": "edge lines and dashed centre line",
    "road_3.jpg": "centre and right lines; left line missed",
    "road_4.jpg": "left line and a grass edge; right line missed",
    "road_5.jpg": "paved street: paving joints outvote the side lines",
}


def main():
    paths = sorted(glob.glob(os.path.join(HERE, "images", "*.jpg")))
    results = []
    for path in paths:
        image = cv2.resize(cv2.imread(path), (640, 480))
        result = detect_lanes(image)
        results.append((os.path.basename(path), result))
        if os.path.basename(path) == "road_1.jpg":
            save_steps(image, result, os.path.join(HERE, "docs", "road_1_steps.png"))
    cols = 3
    rows = -(-len(results) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.9 * rows), squeeze=False)
    for ax, (name, result) in zip(axes.flat, results):
        ax.imshow(cv2.cvtColor(result["output"], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}: {CAPTIONS.get(name, '')}", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(results):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "docs", "real_roads.png"), dpi=110)
    plt.close(fig)
    for name, result in results:
        print(name, len(result["peaks"]), "lines")


if __name__ == "__main__":
    main()
