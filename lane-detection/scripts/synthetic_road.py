"""Draw a synthetic road scene with known lane lines (no photo needed).

Used for the README figure and the tests. The scene has a perspective road
with two solid edge lines and a dashed centre line, a horizon, sky, some
roadside clutter outside the region of interest, and Gaussian noise.
"""
import os
import sys

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
HORIZON_Y = 270
VANISH = (320, 250)


def line_towards_vanishing_point(bottom, y_top=HORIZON_Y):
    """Point on the line from `bottom` to the vanishing point at row y_top."""
    (xb, yb), (xv, yv) = bottom, VANISH
    t = (yb - y_top) / (yb - yv)
    return int(round(xb + t * (xv - xb))), y_top


def make_scene(seed=0, noise_std=8.0):
    rng = np.random.default_rng(seed)
    img = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    img[:HORIZON_Y] = (200, 170, 120)  # sky (BGR)
    img[HORIZON_Y:] = (70, 110, 60)    # grass
    left_b, right_b = (40, HEIGHT), (620, HEIGHT)
    road = np.array([left_b, right_b, line_towards_vanishing_point(right_b),
                     line_towards_vanishing_point(left_b)], np.int32)
    cv2.fillPoly(img, [road], (85, 85, 85))
    lines = {}
    for name, bottom in (("left", (80, HEIGHT)), ("right", (580, HEIGHT))):
        top = line_towards_vanishing_point(bottom)
        cv2.line(img, bottom, top, (235, 235, 235), 7)
        lines[name] = (bottom, top)
    # Dashed centre line.
    bottom, top = (320, HEIGHT), (320, HORIZON_Y)
    for y in range(HEIGHT, HORIZON_Y, -40):
        cv2.line(img, (320, y), (320, max(HORIZON_Y, y - 22)), (60, 210, 230), 6)
    lines["centre"] = (bottom, top)
    # Clutter outside the region of interest: trees and a sign.
    for x in (20, 110, 520, 610):
        cv2.rectangle(img, (x, 170), (x + 10, HORIZON_Y + 10), (40, 60, 90), -1)
        cv2.circle(img, (x + 5, 160), 28, (40, 120, 40), -1)
    cv2.rectangle(img, (470, 200), (510, 230), (30, 30, 200), -1)
    noisy = img.astype(np.float32) + rng.normal(0, noise_std, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), lines


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("docs", "synthetic_road.png")
    img, _ = make_scene()
    cv2.imwrite(out, img)
    print("wrote", out)


if __name__ == "__main__":
    main()
