# Assignment 1: road lane detection with a Hough transform

Finds straight lane markings in a road image: median blur, Canny edges, a
polygon region of interest, then a Hough transform written from scratch in
NumPy to find the lines, with peak picking and non-maximum suppression. Part
II of assignment 1 of CSE 358 Computer Vision (February to March 2025).

![Every stage of the pipeline on a road photo](docs/road_1_steps.png)

**Origin and credits.** A team assignment, by Ibrahim Mohamed (me), Ahmed
Reda ([@reda1609](https://github.com/reda1609)) and Hattan Yossri
([@R4DIOAKTIV](https://github.com/R4DIOAKTIV)). The original repository is
[R4DIOAKTIV/Road-Lane-Detection](https://github.com/R4DIOAKTIV/Road-Lane-Detection);
its commits are Hattan's and mine. The course provided the function outline.
Hattan wrote the first working Hough accumulator, peak picking and line
drawing; I wrote the edge detection and region-of-interest steps and reworked
the Hough and drawing code. This folder
is a rewrite of that code (see "What changed" below); the approach and the
parameter choices are the team's.

## How it works

1. **Median blur** (7x7) removes speckle noise but keeps edges sharp.
2. **Canny** (thresholds 100 and 200, from OpenCV) turns the image into a
   binary edge map. The assignment allowed OpenCV for this step.
3. **Region of interest.** A triangle from both bottom corners to a point just
   below the image centre keeps the road and drops edges from the sky, trees
   and signs.
4. **Hough transform.** Any line can be written as
   `x cos(theta) + y sin(theta) = rho`: theta is the direction of the line's
   normal (0 to 180 degrees) and rho its signed distance from the top-left
   corner. Each edge pixel votes once for every theta, in the rho bin of the
   line through it at that angle. Pixels on the same straight line all vote for
   the same (rho, theta) cell, so lines show up as bright peaks in the
   accumulator (bottom-left panel above). Rho bins are 1 pixel and theta steps
   1 degree.
5. **Peak picking.** Keep cells with at least 35% of the top vote count that
   are also the largest in a window of 21 rho bins by 7 theta bins
   (non-maximum suppression). The window wraps around in theta, because a line
   at 179 degrees is the same as one at -1 degree with rho negated.
6. **Drawing.** Each peak becomes an infinite line, clipped to the region of
   interest and drawn on the image.

## Results

**Road photos.** Five photos from the CSE 358 assignment materials (original
source unknown), resized to 640x480 and run with the default settings (`python scripts/make_gallery.py`):

![Detected lines on five road photos](docs/real_roads.png)

| Photo | Outcome |
|---|---|
| road_1 | Both edge lines of a straight rural road |
| road_2 | Left edge, dashed centre line and part of the right edge |
| road_3 | Yellow centre line and right edge; the left edge line is missed, because both sides of the yellow line and the right line take the top places |
| road_4 | The left lane line and a grass edge; the right line is missed. The horizon is low in this photo, so the fixed triangle does not fit the road |
| road_5 | Fails: on a paved street, the joints between paving stones outvote the yellow side lines |

So it works on straight, well-marked roads seen from the usual camera
height, and the failures come from the fixed region of interest and from
taking the strongest lines without any lane logic. The photos are from the
CSE 358 assignment materials; their original source is unknown.

**Synthetic test scene.** `scripts/synthetic_road.py` draws a 640x480 road
with known lines (two solid edge lines, a dashed centre line, roadside
clutter, Gaussian noise with standard deviation 8 grey levels); the tests use
it. The pipeline finds 4 lines there: the left edge line, the dashed centre
line, and the right edge line twice, once for each side of the painted stripe
(its two edges fall 11 rho bins apart, just outside the suppression window).
The dashed centre line gets 79 votes against 202 for the strongest line,
which is why the threshold is 35% rather than the 86% the course version
used.

![Every stage on the synthetic scene](docs/synthetic_road_steps.png)

Speed: building the accumulator for the synthetic scene (1,376 edge pixels
inside the region) takes about 39 ms with the vectorised code against about
520 ms for the original per-pixel loop, on a laptop CPU (AMD Ryzen 7 6800H,
Python 3.12, NumPy, mean of 5 runs for the vectorised code, 1 run for the
loop).

## Run it

From this folder, with the shared requirements installed
(`pip install -r ../requirements.txt`):

```
python main.py path/to/road.jpg --out lanes.png --steps steps.png
python scripts/make_gallery.py                               # figures for the photos in images/
python scripts/synthetic_road.py docs/synthetic_road.png     # regenerate the test scene
python -m pytest tests
```

`main.py --help` lists the options (vote threshold, maximum number of lines).

## Tests

`tests/test_lanes.py` checks that the vectorised accumulator is identical to
a plain per-pixel loop, that single lines at known (rho, theta) are recovered
within 1.5 pixels and 1 degree, that results agree with OpenCV's
`cv2.HoughLines` on two crossing lines, that peaks at the theta wraparound and
at the accumulator border are handled, the region mask, line clipping, and
that the synthetic road's three lane lines are found.

## What changed from the course version

- The accumulator is built with NumPy in one step instead of a Python loop
  over every edge pixel and angle (same votes; a test checks they are equal).
- Rho is rounded to the nearest bin instead of truncated, and the rho range
  includes both ends, so the largest possible rho no longer indexes past the
  end of the array.
- Non-maximum suppression handles the array borders and the theta wraparound;
  the course version's 3x3 check failed at the borders.
- Peaks are kept above 35% of the maximum, with a wider suppression window,
  instead of above 86% with a 3x3 window.
- The pipeline returns its intermediate results and saves figures instead of
  opening OpenCV windows, and reads its input from the command line.

## Known limitations

- **Straight lines only.** Curved lanes, or lanes far ahead, are not modelled.
- **Fixed region of interest** tuned for a camera looking straight down the
  road; it has to be changed for other camera positions.
- **No left/right lane logic.** It returns the strongest lines, so a thick
  stripe can come out twice (one line per edge), as in the figure.
- **Few test photos.** Five photos and one synthetic scene; no labelled
  data, so there is no accuracy number.
