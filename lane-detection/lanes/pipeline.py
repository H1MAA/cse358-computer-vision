"""Road lane detection with a Hough transform written from scratch.

Pipeline: median blur -> Canny edges -> polygon region of interest ->
Hough accumulation in (rho, theta) space -> peak picking with non-maximum
suppression -> lines drawn back on the image, clipped to the region.

A line is written in normal form, x cos(theta) + y sin(theta) = rho, where
(x, y) are pixel coordinates (x to the right, y down), theta is in [0, 180)
degrees and rho is in pixels, possibly negative. Every edge pixel votes for
all the (rho, theta) pairs of lines through it; real lines collect many votes.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def median_blur(image, ksize=7):
    """Median filter: removes speckle noise while keeping edges sharp."""
    return cv2.medianBlur(image, ksize)


def canny_edges(image, low=100, high=200):
    """Binary edge map (0 or 255) from OpenCV's Canny detector."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)


def default_roi(width, height):
    """Triangle covering the road ahead: both bottom corners (slightly outside
    the image) and a point just below the image centre."""
    return np.array([
        [width + 20, height],
        [-20, height],
        [width // 2 - 10, height * 6 // 10],
    ], dtype=np.int32)


def region_of_interest(edges, polygon):
    """Keep only the edge pixels inside the polygon."""
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
    return cv2.bitwise_and(edges, mask)


@dataclass
class HoughSpace:
    accumulator: np.ndarray  # votes, shape (len(rhos), len(thetas))
    rhos: np.ndarray         # rho value of each row, in pixels
    thetas: np.ndarray       # theta value of each column, in radians


def hough_accumulator(edges, theta_step_deg=1.0):
    """Vote in (rho, theta) space for every non-zero pixel of `edges`.

    Rho bins are 1 pixel wide and cover [-D, D], where D is the image
    diagonal; theta covers [0, 180) degrees in `theta_step_deg` steps.
    """
    height, width = edges.shape
    diag = int(np.ceil(np.hypot(height, width)))
    thetas = np.deg2rad(np.arange(0.0, 180.0, theta_step_deg))
    rhos = np.arange(-diag, diag + 1, dtype=np.float64)
    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.int32)

    ys, xs = np.nonzero(edges)
    if len(xs):
        # (n_pixels, n_thetas) matrix of rho values, rounded to the nearest bin.
        rho = xs[:, None] * np.cos(thetas)[None, :] + ys[:, None] * np.sin(thetas)[None, :]
        rho_idx = np.rint(rho).astype(np.int64) + diag
        theta_idx = np.broadcast_to(np.arange(len(thetas)), rho_idx.shape)
        np.add.at(accumulator, (rho_idx.ravel(), theta_idx.ravel()), 1)
    return HoughSpace(accumulator, rhos, thetas)


def find_peaks(space, rel_threshold=0.5, min_votes=1, neighbourhood=(21, 7), max_lines=None):
    """Local maxima of the accumulator above a threshold.

    A cell is kept if it has at least `rel_threshold` times the largest vote
    count (and at least `min_votes`), and no cell in the surrounding window of
    `neighbourhood` = (rho cells, theta cells) has more votes (non-maximum
    suppression). The default window is wide in rho so that the two edges of
    one painted stripe, a few pixels apart, count as one line. Theta wraps around: theta = 0 and theta = 179 degrees are
    neighbours, with rho flipped in sign. Returns [(rho, theta, votes), ...],
    strongest first.
    """
    acc = space.accumulator
    if acc.max() == 0:
        return []
    threshold = max(min_votes, rel_threshold * acc.max())
    if isinstance(neighbourhood, int):
        neighbourhood = (neighbourhood, neighbourhood)
    wr, wt = neighbourhood
    rr, rt = wr // 2, wt // 2
    # Pad rho with zeros; pad theta by wrapping with the rho axis reversed.
    wrapped = np.concatenate([acc[::-1, -rt:], acc, acc[::-1, :rt]], axis=1) if rt else acc
    padded = np.pad(wrapped, ((rr, rr), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (wr, wt))
    local_max = windows.max(axis=(2, 3))
    is_peak = (acc >= threshold) & (acc == local_max)
    rho_idx, theta_idx = np.nonzero(is_peak)
    votes = acc[rho_idx, theta_idx]
    order = np.argsort(-votes, kind="stable")
    peaks = [(float(space.rhos[rho_idx[i]]), float(space.thetas[theta_idx[i]]), int(votes[i])) for i in order]
    return peaks[:max_lines] if max_lines else peaks


def _segment_intersection(p1, p2, q1, q2):
    """Intersection point of segments p1-p2 and q1-q2, or None."""
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = p1, p2, q1, q2
    denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    if denom == 0:
        return None
    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom
    ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom
    if 0 <= ua <= 1 and 0 <= ub <= 1:
        return (x1 + ua * (x2 - x1), y1 + ua * (y2 - y1))
    return None


def clip_line_to_polygon(rho, theta, polygon, length=10000):
    """Segment of the infinite line (rho, theta) inside a convex polygon.

    Returns ((x1, y1), (x2, y2)) as integer points, or None if the line misses it.
    """
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    p1 = (x0 - length * b, y0 + length * a)
    p2 = (x0 + length * b, y0 - length * a)
    hits = []
    pts = [tuple(map(float, p)) for p in polygon]
    for i in range(len(pts)):
        hit = _segment_intersection(p1, p2, pts[i], pts[(i + 1) % len(pts)])
        if hit is not None and all(np.hypot(hit[0] - h[0], hit[1] - h[1]) > 1e-6 for h in hits):
            hits.append(hit)
    if len(hits) < 2:
        return None
    return tuple(int(round(v)) for v in hits[0]), tuple(int(round(v)) for v in hits[1])


def draw_lines(image, peaks, polygon, colour=(0, 255, 0), thickness=3):
    """Copy of `image` with each (rho, theta, votes) line drawn inside the polygon."""
    out = image.copy()
    for rho, theta, _ in peaks:
        segment = clip_line_to_polygon(rho, theta, polygon)
        if segment is not None:
            cv2.line(out, segment[0], segment[1], colour, thickness)
    return out


def detect_lanes(image, roi=None, blur_ksize=7, canny=(100, 200), rel_threshold=0.35, max_lines=6):
    """Run the full pipeline on a BGR image. Returns a dict of intermediate results."""
    height, width = image.shape[:2]
    roi = default_roi(width, height) if roi is None else np.asarray(roi, dtype=np.int32)
    blurred = median_blur(image, blur_ksize)
    edges = canny_edges(blurred, *canny)
    masked = region_of_interest(edges, roi)
    space = hough_accumulator(masked)
    peaks = find_peaks(space, rel_threshold=rel_threshold, max_lines=max_lines)
    return {
        "roi": roi, "blurred": blurred, "edges": edges, "masked": masked,
        "space": space, "peaks": peaks, "output": draw_lines(image, peaks, roi),
    }
