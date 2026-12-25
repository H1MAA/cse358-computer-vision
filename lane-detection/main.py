"""Detect road lanes in an image.

Usage:

    python main.py path/to/road.jpg --out lanes.png
    python main.py path/to/road.jpg --out lanes.png --steps steps.png

The image is resized to 640x480 first, as in the original assignment code.
--steps also saves a panel with every intermediate stage.
"""
import argparse

import cv2

from lanes import detect_lanes
from lanes.figures import save_steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--out", default="lanes.png")
    p.add_argument("--steps", default=None, help="optional path for a panel of every stage")
    p.add_argument("--threshold", type=float, default=0.35,
                   help="keep peaks with at least this fraction of the top vote count")
    p.add_argument("--max_lines", type=int, default=6)
    args = p.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read {args.image}")
    image = cv2.resize(image, (640, 480))
    result = detect_lanes(image, rel_threshold=args.threshold, max_lines=args.max_lines)
    cv2.imwrite(args.out, result["output"])
    if args.steps:
        save_steps(image, result, args.steps)
    for rho, theta, votes in result["peaks"]:
        print(f"rho = {rho:7.1f} px, theta = {theta * 180 / 3.141592653589793:5.1f} deg, {votes} votes")
    print(f"{len(result['peaks'])} lines -> {args.out}")


if __name__ == "__main__":
    main()
