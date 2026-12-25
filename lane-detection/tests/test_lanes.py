import cv2
import numpy as np
import pytest

from lanes import (
    clip_line_to_polygon,
    default_roi,
    detect_lanes,
    find_peaks,
    hough_accumulator,
    region_of_interest,
)
from synthetic_road import make_scene


def line_image(rho, theta_deg, shape=(200, 300)):
    """Binary image with the pixels of one line x cos t + y sin t = rho."""
    img = np.zeros(shape, np.uint8)
    t = np.deg2rad(theta_deg)
    a, b = np.cos(t), np.sin(t)
    x0, y0 = a * rho, b * rho
    p1 = (int(round(x0 - 1000 * b)), int(round(y0 + 1000 * a)))
    p2 = (int(round(x0 + 1000 * b)), int(round(y0 - 1000 * a)))
    cv2.line(img, p1, p2, 255, 1)
    return img


def brute_force_accumulator(edges):
    """The original assignment's loop: one vote per edge pixel per degree."""
    h, w = edges.shape
    diag = int(np.ceil(np.hypot(h, w)))
    thetas = np.deg2rad(np.arange(0, 180))
    acc = np.zeros((2 * diag + 1, 180), np.int32)
    for y, x in zip(*np.nonzero(edges)):
        for t, theta in enumerate(thetas):
            acc[int(np.rint(x * np.cos(theta) + y * np.sin(theta))) + diag, t] += 1
    return acc


def test_vectorised_accumulator_matches_the_loop():
    rng = np.random.default_rng(0)
    edges = (rng.random((40, 60)) > 0.97).astype(np.uint8) * 255
    assert np.array_equal(hough_accumulator(edges).accumulator, brute_force_accumulator(edges))


@pytest.mark.parametrize("rho, theta", [(100, 30), (150, 90), (80, 0), (-40, 135), (120, 60)])
def test_single_line_is_recovered(rho, theta):
    space = hough_accumulator(line_image(rho, theta))
    peaks = find_peaks(space, rel_threshold=0.9, max_lines=1)
    found_rho, found_theta, _ = peaks[0]
    assert abs(found_rho - rho) <= 1.5
    assert abs(np.rad2deg(found_theta) - theta) <= 1.0


def test_agrees_with_opencv_houghlines():
    edges = np.maximum(line_image(100, 30), line_image(150, 100))
    ours = find_peaks(hough_accumulator(edges), rel_threshold=0.5, max_lines=2)
    cv = cv2.HoughLines(edges, 1, np.pi / 180, threshold=60)[:2, 0]
    ours_set = sorted((round(r), round(np.rad2deg(t))) for r, t, _ in ours)
    cv_set = sorted((round(r), round(np.rad2deg(t))) for r, t in cv)
    for (r1, t1), (r2, t2) in zip(ours_set, cv_set):
        assert abs(r1 - r2) <= 2 and abs(t1 - t2) <= 1


def test_peaks_at_theta_wraparound_are_merged():
    # A near-vertical line lands at theta ~0 or ~180 degrees with opposite rho;
    # the two must not both survive non-maximum suppression.
    edges = line_image(150, 0.0)
    peaks = find_peaks(hough_accumulator(edges), rel_threshold=0.3)
    near_vertical = [p for p in peaks if np.rad2deg(p[1]) < 3 or np.rad2deg(p[1]) > 177]
    assert len(near_vertical) == 1


def test_peaks_on_the_accumulator_border_do_not_crash():
    edges = np.zeros((50, 50), np.uint8)
    edges[0, 0] = 255  # a single pixel at the origin: votes at rho = 0 for every theta
    peaks = find_peaks(hough_accumulator(edges), rel_threshold=0.5)
    assert peaks and all(abs(r) < 1 for r, _, _ in peaks)


def test_empty_image_gives_no_lines():
    assert find_peaks(hough_accumulator(np.zeros((30, 30), np.uint8))) == []


def test_region_of_interest_masks_outside():
    edges = np.full((100, 100), 255, np.uint8)
    masked = region_of_interest(edges, np.array([[0, 99], [99, 99], [50, 50]]))
    assert masked[10, 10] == 0 and masked[95, 50] == 255


def test_clip_line_to_polygon():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    seg = clip_line_to_polygon(50.0, 0.0, square)  # vertical line x = 50
    assert seg is not None and {p[0] for p in seg} == {50} and {p[1] for p in seg} == {0, 100}
    assert clip_line_to_polygon(500.0, 0.0, square) is None


def test_synthetic_road_lanes_are_found():
    img, lines = make_scene(seed=0)
    result = detect_lanes(img)
    thetas = [np.rad2deg(t) for _, t, _ in result["peaks"]]
    # Left line leans one way (theta < 90), right line the other (theta > 90),
    # and the dashed centre line is vertical (theta near 0).
    assert any(30 < t < 60 for t in thetas)
    assert any(120 < t < 150 for t in thetas)
    assert any(t < 3 or t > 177 for t in thetas)
    assert np.array_equal(result["roi"], default_roi(640, 480))
