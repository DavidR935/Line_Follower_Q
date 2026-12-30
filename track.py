"""Stage 1: the line the robot will follow.

A track is a closed line painted on the floor, like black tape on a white
table. It is stored as a list of points; joining each point to the next one
with a straight segment gives the line. All distances are in centimeters.
"""

import numpy as np

MEAN_RADIUS = 60.0
LINE_HALF_WIDTH = 1.0  # the tape is 2 cm wide


def make_line(rng, n=300):
    """Centerline of a random closed track: `n` points, shape (n, 2).

    A circle of radius MEAN_RADIUS plus three waves, so every seed gives a
    different shape with left and right curves.
    """
    # endpoint=False avoids repeating the first point: 0 and 2π are the same place.
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.full(n, MEAN_RADIUS)
    for k in (2, 3, 4):
        amplitude = rng.uniform(2.0, 6.0)
        phase = rng.uniform(0, 2 * np.pi)
        r = r + amplitude * np.cos(k * theta + phase)
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)])


def distance_to_segment(p, a, b):
    """Shortest distance from point `p` to the segment that goes from `a` to `b`.

    `p`, `a` and `b` are arrays with two numbers each: (x, y).

    Steps:
      1. ab = b - a   (the segment as an arrow)
         ap = p - a   (the arrow from the start of the segment to the point)
      2. t = (ap · ab) / (ab · ab)
         t says how far along the segment the closest point is:
         0 is `a`, 1 is `b`, 0.5 is the middle.
      3. Keep t between 0 and 1, so the closest point never leaves the segment.
      4. closest = a + t * ab
      5. Return the distance from `p` to `closest`, as a float.
    """
    ab = b - a
    ap = p - a
    t = np.dot(ap, ab) / np.dot(ab , ab)
    t = np.clip(t, 0, 1)
    closest = a + t * ab
    return np.linalg.norm(p - closest)


def distance_to_line(p, line):
    """Shortest distance from point `p` to the whole closed line.

    These are the steps of `distance_to_segment`, done for all the segments
    at once so it is fast enough to train with. A test checks that both give
    the same answer.
    """
    # np.roll shifts the points by one, so each point is paired with the next
    # and the last one is paired with the first: that closes the line.
    a = line
    b = np.roll(line, -1, axis=0)
    ab = b - a
    ap = p - a
    # One t per segment: the dot products are taken row by row.
    t = np.sum(ap * ab, axis=1) / np.sum(ab * ab, axis=1)
    t = np.clip(t, 0, 1)
    closest = a + t[:, None] * ab
    return float(np.min(np.linalg.norm(p - closest, axis=1)))


def on_line(p, line, half_width=LINE_HALF_WIDTH):
    """True if point `p` is on the tape: at most `half_width` from the line.

    This is what one sensor of the robot will answer in stage 3.
    Exactly `half_width` away still counts as on the line.
    """
    return distance_to_line(p, line) <= half_width
